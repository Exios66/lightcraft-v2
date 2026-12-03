//! MI-GAN (Sargsyan, Navasardyan, Xu and Shi, ICCV 2023), the 512 × 512 generator, on candle.
//!
//! Ported from `lib/model_zoo/migan_inference.py` of https://github.com/Picsart-AI-Research/MI-GAN
//! (MIT License, Copyright (c) 2024 Picsart AI Research (PAIR)), translated to Rust by the
//! LightCraft contributors (2026) and checked against the published ONNX graph. See NOTICE.
//!
//! The network is a U-Net of separable convolutions. Every block is [`Sep`]: a depthwise 3×3
//! convolution with bias, the activation, an optional 2× downsample, a pointwise 1×1
//! convolution, an optional 2× upsample, optional fixed noise, and the activation again. The
//! encoder halves the resolution from 512 to 4, keeping each level's features; the synthesis
//! network doubles it back, adding those features and building the RGB image level by level.
//!
//! Internally a feature map is a `[H, W, C]` tensor, so every shifted window of the depthwise
//! convolutions is a contiguous slice (see [`depthwise3_act`]).

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use crate::onnx::{Initializer, read_initializers};
use crate::{Error, Inpaint, MODEL_ID};

/// Side of the model's square input and output.
pub const SIDE: usize = 512;

/// Largest file [`MiGan::load`] reads (the pinned model is 29.5 MB).
const MAX_FILE_BYTES: u64 = 64 << 20;

/// The resolutions of the encoder blocks, `b512` … `b4`.
const ENCODER: [usize; 8] = [512, 256, 128, 64, 32, 16, 8, 4];

/// The activation's gain, √2.
const GAIN: f64 = std::f64::consts::SQRT_2;

/// Feature channels at resolution `r`.
fn channels(r: usize) -> usize {
    (32768 / r).min(512)
}

/// The activation: leaky ReLU (slope 0.2), times √2, clamped to ±256.
fn act(x: &Tensor) -> candle_core::Result<Tensor> {
    x.maximum(&x.affine(0.2, 0.0)?)?.affine(GAIN, 0.0)?.clamp(-256f32, 256f32)
}

/// Run `f(first_row, rows)` over row bands of an `h`-row map, one thread per band on the CPU, and
/// stack the results along axis 0. candle runs element-wise operations on one thread; the bands
/// spread them over the cores. On a GPU the whole map is one band.
fn bands(device: &Device, h: usize, f: impl Fn(usize, usize) -> candle_core::Result<Tensor> + Sync) -> candle_core::Result<Tensor> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let n = if device.is_cpu() { threads.min(h / 16).max(1) } else { 1 };
    if n == 1 {
        return f(0, h);
    }
    let f = &f;
    let parts = std::thread::scope(|s| {
        let workers: Vec<_> = (0..n).map(|i| (i * h / n, (i + 1) * h / n - i * h / n)).map(|(r0, rows)| s.spawn(move || f(r0, rows))).collect();
        workers
            .into_iter()
            .map(|w| w.join().unwrap_or_else(|_| Err(candle_core::Error::Msg("a fill worker thread failed".into()))))
            .collect::<candle_core::Result<Vec<_>>>()
    })?;
    Tensor::cat(&parts, 0)
}

/// A depthwise 3×3 convolution with zero padding 1 and bias, of `x` `[H, W, C]`, followed by the
/// activation. `taps[3·ky + kx]` is `[1, C]`.
///
/// The input is padded to `[H + 3, W + 2]`. In a band of rows, flattened, tap `(ky, kx)` of every
/// output pixel is one contiguous slice, starting `ky·(W + 2) + kx` pixels in; the sum is computed
/// on a `W + 2` wide grid whose last two columns are discarded.
fn depthwise3_act(x: &Tensor, taps: &[Tensor; 9], bias: &Tensor) -> candle_core::Result<Tensor> {
    let (h, w, c) = x.dims3()?;
    let wp = w + 2;
    let xp = x.pad_with_zeros(0, 1, 2)?.pad_with_zeros(1, 1, 1)?;
    bands(x.device(), h, |r0, rows| {
        let band = xp.narrow(0, r0, rows + 3)?.reshape(((rows + 3) * wp, c))?;
        let n = rows * wp;
        let mut acc = band.narrow(0, 0, n)?.broadcast_mul(&taps[0])?;
        for (k, tap) in taps.iter().enumerate().skip(1) {
            acc = (acc + band.narrow(0, (k / 3) * wp + k % 3, n)?.broadcast_mul(tap)?)?;
        }
        act(&acc.broadcast_add(bias)?.reshape((rows, wp, c))?.narrow(1, 0, w)?.contiguous()?)
    })
}

/// A 1×1 convolution of `x` `[H, W, Ci]` by `w` `[Ci, Co]`, plus `bias` `[1, Co]` if given.
fn pointwise(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
    let (h, wd, ci) = x.dims3()?;
    let mut y = x.reshape((h * wd, ci))?.matmul(w)?;
    if let Some(b) = bias {
        y = y.broadcast_add(b)?;
    }
    y.reshape((h, wd, w.dim(1)?))
}

/// Swap the two spatial axes of `[A, B, C]`.
fn swap(x: &Tensor) -> candle_core::Result<Tensor> {
    x.transpose(0, 1)?.contiguous()
}

/// Halve axis 0 of `[A, B, C]`: the filter `[1, 3, 3, 1] / 8` at stride 2 with zero padding 1,
/// so `out[i] = (x[2i−1] + 3·x[2i] + 3·x[2i+1] + x[2i+2]) / 8`.
fn down_rows(x: &Tensor) -> candle_core::Result<Tensor> {
    let (a, b, c) = x.dims3()?;
    let n = a / 2;
    // rows of the padded input: even[i] = x[2i−1], odd[i] = x[2i]
    let pairs = x.pad_with_zeros(0, 1, 1)?.reshape((n + 1, 2, b * c))?;
    let even = pairs.narrow(1, 0, 1)?.contiguous()?.reshape((n + 1, b, c))?;
    let odd = pairs.narrow(1, 1, 1)?.contiguous()?.reshape((n + 1, b, c))?;
    let outer = (even.narrow(0, 0, n)? + odd.narrow(0, 1, n)?)?;
    let inner = (odd.narrow(0, 0, n)? + even.narrow(0, 1, n)?)?;
    outer.affine(0.125, 0.0)? + inner.affine(0.375, 0.0)?
}

/// MI-GAN's 2× downsample: the depthwise 4×4 filter `outer([1, 3, 3, 1]) / 64`, stride 2, padding
/// 1, applied as its two separable halves.
fn down(x: &Tensor) -> candle_core::Result<Tensor> {
    swap(&down_rows(&swap(&down_rows(x)?)?)?)
}

/// Double axis 0 of `[A, B, C]`: zero-stuffing then the filter `[1, 3, 3, 1] / 4` with padding 2
/// before and 1 after, which leaves `out[2m] = (x[m−1] + 3·x[m]) / 4` and
/// `out[2m+1] = (3·x[m] + x[m+1]) / 4`.
fn up_rows(x: &Tensor) -> candle_core::Result<Tensor> {
    let (a, b, c) = x.dims3()?;
    let xp = x.pad_with_zeros(0, 1, 1)?;
    let mid = xp.narrow(0, 1, a)?.affine(0.75, 0.0)?;
    let even = (xp.narrow(0, 0, a)?.affine(0.25, 0.0)? + &mid)?;
    let odd = (mid + xp.narrow(0, 2, a)?.affine(0.25, 0.0)?)?;
    Tensor::stack(&[even, odd], 1)?.reshape((2 * a, b, c))
}

/// MI-GAN's 2× upsample: each pixel at the top-left of its 2×2 block, zeros elsewhere, padded 2
/// before and 1 after, then the depthwise 4×4 filter `outer([1, 3, 3, 1]) / 16`, applied as its two
/// separable halves.
fn up(x: &Tensor) -> candle_core::Result<Tensor> {
    swap(&up_rows(&swap(&up_rows(x)?)?)?)
}

/// A separable convolution block.
struct Sep {
    /// Depthwise 3×3 weights, one `[1, Ci]` tensor per tap.
    taps: [Tensor; 9],
    /// Depthwise bias, `[1, Ci]`.
    bias: Tensor,
    /// Pointwise weights, `[Ci, Co]`.
    pw: Tensor,
    down: bool,
    up: bool,
    /// Fixed noise (already scaled by its strength), `[R, R, 1]`.
    noise: Option<Tensor>,
}

impl Sep {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let mut y = depthwise3_act(x, &self.taps, &self.bias)?;
        if self.down {
            y = down(&y)?;
        }
        let mut y = pointwise(&y, &self.pw, None)?;
        if self.up {
            y = up(&y)?;
        }
        bands(y.device(), y.dim(0)?, |r0, rows| {
            let band = y.narrow(0, r0, rows)?;
            match &self.noise {
                Some(n) => act(&band.broadcast_add(&n.narrow(0, r0, rows)?)?),
                None => act(&band),
            }
        })
    }
}

/// A 1×1 convolution with bias (`fromrgb`, `torgb`).
struct Conv1x1 {
    /// `[Ci, Co]`.
    w: Tensor,
    /// `[1, Co]`.
    b: Tensor,
}

impl Conv1x1 {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        pointwise(x, &self.w, Some(&self.b))
    }
}

struct Block {
    conv1: Sep,
    conv2: Sep,
}

struct SynthesisBlock {
    conv1: Sep,
    conv2: Sep,
    torgb: Conv1x1,
}

/// The loaded MI-GAN generator.
pub struct MiGan {
    device: Device,
    fromrgb: Conv1x1,
    /// `b512` … `b4`.
    encoder: Vec<Block>,
    /// `b4` … `b512`.
    synthesis: Vec<SynthesisBlock>,
}

impl MiGan {
    /// Load the generator from MI-GAN's published `migan.onnx`. Fails with [`Error::Missing`] if
    /// there is no file at `path`, and with [`Error::Model`] if it is not readable ONNX or lacks a
    /// tensor the network needs (the error names the first missing or mis-shaped one).
    pub fn load(path: &Path, device: &Device) -> Result<MiGan, Error> {
        let meta = match std::fs::metadata(path) {
            Ok(m) if m.is_file() => m,
            Ok(_) => return Err(Error::Missing(path.to_path_buf())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(Error::Missing(path.to_path_buf())),
            Err(e) => return Err(Error::Model(format!("can't read {}: {e}", path.display()))),
        };
        if meta.len() > MAX_FILE_BYTES {
            return Err(Error::Model(format!("{} is {} bytes, more than any MI-GAN model", path.display(), meta.len())));
        }
        let bytes = std::fs::read(path).map_err(|e| Error::Model(format!("can't read {}: {e}", path.display())))?;
        let weights = Weights::new(read_initializers(&bytes)?, device.clone())?;
        weights.build()
    }

    /// Run the generator on `x`, `[1, 4, 512, 512]`: channel 0 is the mask minus 0.5 (known
    /// pixels 0.5, holes −0.5), channels 1–3 the image scaled to −1..1 and zeroed in the holes.
    /// Returns the image `[1, 3, 512, 512]`, nominally −1..1, on the model's device.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, Error> {
        if x.dims() != [1, 4, SIDE, SIDE] {
            return Err(Error::Model(format!("input shape {:?}, expected [1, 4, {SIDE}, {SIDE}]", x.dims())));
        }
        let x = x.to_device(&self.device)?.to_dtype(DType::F32)?.squeeze(0)?.permute((1, 2, 0))?.contiguous()?;
        let mut x = bands(&self.device, SIDE, |r0, rows| act(&self.fromrgb.forward(&x.narrow(0, r0, rows)?)?))?;
        let mut feats = Vec::with_capacity(self.encoder.len());
        for b in &self.encoder {
            let feat = b.conv1.forward(&x)?;
            x = b.conv2.forward(&feat)?;
            feats.push(feat);
        }
        let mut img: Option<Tensor> = None;
        for (b, feat) in self.synthesis.iter().zip(feats.iter().rev()) {
            x = (b.conv1.forward(&x)? + feat)?;
            x = b.conv2.forward(&x)?;
            let rgb = b.torgb.forward(&x)?;
            img = Some(match img {
                Some(i) => (up(&i)? + rgb)?,
                None => rgb,
            });
        }
        let img = img.ok_or_else(|| Error::Model("the network has no synthesis blocks".into()))?;
        Ok(img.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?)
    }
}

impl Inpaint for MiGan {
    fn id(&self) -> &str {
        MODEL_ID
    }

    fn inpaint(&self, rgb: &[[f32; 3]], known: &[bool], w: usize, h: usize) -> Result<Vec<[f32; 3]>, Error> {
        if w == 0 || h == 0 || w.checked_mul(h).is_none_or(|n| rgb.len() != n || known.len() != n) {
            return Err(Error::Model(format!("{} pixels and {} mask values for a {w}×{h} image", rgb.len(), known.len())));
        }
        if known.iter().all(|&k| k) {
            return Ok(rgb.to_vec());
        }
        let cpu = Device::Cpu;
        let planar: Vec<f32> = (0..3).flat_map(|c| rgb.iter().map(move |p| p[c])).collect();
        let mut img = Tensor::from_vec(planar, (1, 3, h, w), &cpu)?;
        let mask: Vec<f32> = known.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
        let mut m = Tensor::from_vec(mask, (1, 1, h, w), &cpu)?;
        let resized = (w, h) != (SIDE, SIDE);
        if resized {
            img = img.upsample_bilinear2d(SIDE, SIDE, false)?;
            m = m.upsample_nearest2d(SIDE, SIDE)?;
        }
        let x = Tensor::cat(&[m.affine(1.0, -0.5)?, img.affine(2.0, -1.0)?.broadcast_mul(&m)?], 1)?;
        let mut y = self.forward(&x)?.to_device(&cpu)?.affine(0.5, 0.5)?.clamp(0f32, 1f32)?;
        if resized {
            y = y.upsample_bilinear2d(h, w, false)?;
        }
        let y = y.squeeze(0)?.permute((1, 2, 0))?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        Ok(rgb.iter().zip(known).zip(y.chunks_exact(3)).map(|((&p, &k), q)| if k { p } else { [q[0], q[1], q[2]] }).collect())
    }
}

/// The initializers by name, and the noise maps.
struct Weights {
    device: Device,
    by_name: HashMap<String, Initializer>,
    /// The noise maps, sorted by name: `b8.conv1`, `b8.conv2`, `b16.conv1`, … `b512.conv2`.
    noise: Vec<Initializer>,
}

impl Weights {
    fn new(initializers: Vec<Initializer>, device: Device) -> Result<Self, Error> {
        let mut by_name = HashMap::new();
        let mut noise = Vec::new();
        for t in initializers {
            // The exporter names its constants by number; the noise maps are the square 2-D ones.
            if !t.name.starts_with("model.") && t.dims.len() == 2 && t.dims[0] == t.dims[1] {
                let n: u64 = t.name.parse().map_err(|_| Error::Model(format!("unexpected tensor {} of shape {:?}", t.name, t.dims)))?;
                noise.push((n, t));
            } else {
                by_name.insert(t.name.clone(), t);
            }
        }
        noise.sort_by_key(|(n, _)| *n);
        Ok(Self { device, by_name, noise: noise.into_iter().map(|(_, t)| t).collect() })
    }

    /// Noise map `i` (in the order of [`Weights::noise`]), `[R, R, 1]`.
    fn noise(&self, i: usize, r: usize) -> Result<Tensor, Error> {
        let t = self.noise.get(i).ok_or_else(|| Error::Model(format!("missing noise map {} ({r}×{r})", i + 1)))?;
        if t.dims != [r, r] {
            return Err(Error::Model(format!("noise map {} has shape {:?}, expected [{r}, {r}]", t.name, t.dims)));
        }
        Ok(Tensor::from_slice(&t.data, (r, r, 1), &self.device)?)
    }

    fn get(&self, name: &str, dims: &[usize]) -> Result<&[f32], Error> {
        let t = self.by_name.get(name).ok_or_else(|| Error::Model(format!("missing tensor {name}")))?;
        if t.dims != dims {
            return Err(Error::Model(format!("tensor {name} has shape {:?}, expected {dims:?}", t.dims)));
        }
        Ok(&t.data)
    }

    /// `[1, n]`.
    fn row(&self, v: Vec<f32>) -> Result<Tensor, Error> {
        let n = v.len();
        Ok(Tensor::from_vec(v, (1, n), &self.device)?)
    }

    /// A `[Co, Ci, 1, 1]` convolution weight, transposed to `[Ci, Co]`.
    fn pointwise(&self, name: &str, ci: usize, co: usize) -> Result<Tensor, Error> {
        let w = self.get(name, &[co, ci, 1, 1])?;
        let t: Vec<f32> = (0..ci).flat_map(|i| (0..co).map(move |o| w[o * ci + i])).collect();
        Ok(Tensor::from_vec(t, (ci, co), &self.device)?)
    }

    fn conv1x1(&self, prefix: &str, ci: usize, co: usize) -> Result<Conv1x1, Error> {
        let w = self.pointwise(&format!("{prefix}.weight"), ci, co)?;
        let b = self.row(self.get(&format!("{prefix}.bias"), &[co])?.to_vec())?;
        Ok(Conv1x1 { w, b })
    }

    fn sep(&self, prefix: &str, ci: usize, co: usize, down: bool, up: bool, noise: Option<Tensor>) -> Result<Sep, Error> {
        let dw = self.get(&format!("{prefix}.conv1.weight"), &[ci, 1, 3, 3])?;
        let taps = (0..9).map(|k| self.row((0..ci).map(|c| dw[c * 9 + k]).collect())).collect::<Result<Vec<_>, _>>()?;
        let taps = <[Tensor; 9]>::try_from(taps).map_err(|_| Error::Model(format!("{prefix}: depthwise taps")))?;
        let bias = self.row(self.get(&format!("{prefix}.conv1.bias"), &[ci])?.to_vec())?;
        let pw = self.pointwise(&format!("{prefix}.conv2.weight"), ci, co)?;
        Ok(Sep { taps, bias, pw, down, up, noise })
    }

    fn build(&self) -> Result<MiGan, Error> {
        let fromrgb = self.conv1x1("model.encoder.b512.fromrgb", 4, channels(SIDE))?;
        let mut encoder = Vec::with_capacity(ENCODER.len());
        for &r in &ENCODER {
            let p = format!("model.encoder.b{r}");
            let (c, last) = (channels(r), r == 4);
            let c2 = if last { c } else { channels(r / 2) };
            encoder.push(Block {
                conv1: self.sep(&format!("{p}.conv1"), c, c, false, false, None)?,
                conv2: self.sep(&format!("{p}.conv2"), c, c2, !last, false, None)?,
            });
        }
        let mut synthesis = Vec::with_capacity(ENCODER.len());
        for (level, &r) in ENCODER.iter().rev().enumerate() {
            let p = format!("model.synthesis.b{r}");
            let co = channels(r);
            let block = if r == 4 {
                SynthesisBlock {
                    conv1: self.sep(&format!("{p}.conv1"), co, co, false, false, None)?,
                    conv2: self.sep(&format!("{p}.conv2"), co, co, false, false, None)?,
                    torgb: self.conv1x1(&format!("{p}.torgb"), co, 3)?,
                }
            } else {
                let ci = channels(r / 2);
                // levels 1.. (b8 …) carry two noise maps each
                let n = 2 * (level - 1);
                SynthesisBlock {
                    conv1: self.sep(&format!("{p}.conv1"), ci, co, false, true, Some(self.noise(n, r)?))?,
                    conv2: self.sep(&format!("{p}.conv2"), co, co, false, false, Some(self.noise(n + 1, r)?))?,
                    torgb: self.conv1x1(&format!("{p}.torgb"), co, 3)?,
                }
            };
            synthesis.push(block);
        }
        let expected = 2 * (ENCODER.len() - 1);
        if self.noise.len() != expected {
            return Err(Error::Model(format!("{} noise maps, expected {expected}", self.noise.len())));
        }
        Ok(MiGan { device: self.device.clone(), fromrgb, encoder, synthesis })
    }
}
