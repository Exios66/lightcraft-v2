//! The integration tests of `lightcraft-fill`, linked into one test binary.
//!
//! The model tests need the pinned `migan.onnx` (`LIGHTCRAFT_FILL_DIR`) and a reference output
//! made by onnxruntime from the same file (`LIGHTCRAFT_FILL_REF`, written by
//! `tools/migan_reference.py`); without them they record a skip.

use std::path::{Path, PathBuf};
use std::time::Instant;

use lightcraft_fill::migan::MiGan;
use lightcraft_fill::onnx::read_initializers;
use lightcraft_fill::{Error, Inpaint, best_device, fetch};

// --- hand-built protobuf ---------------------------------------------------------------------

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn key(field: u64, wire: u64, out: &mut Vec<u8>) {
    varint(field << 3 | wire, out);
}

/// A length-delimited field whose length prefix is `len` (normally `bytes.len()`).
fn bytes_field(field: u64, bytes: &[u8], len: u64, out: &mut Vec<u8>) {
    key(field, 2, out);
    varint(len, out);
    out.extend_from_slice(bytes);
}

/// A FLOAT `TensorProto` with packed dims and `raw_data`, the raw data's length prefix set to
/// `raw_len`.
fn tensor(name: &str, dims: &[u64], data: &[f32], raw_len: u64) -> Vec<u8> {
    let mut t = Vec::new();
    let mut packed = Vec::new();
    for &d in dims {
        varint(d, &mut packed);
    }
    bytes_field(1, &packed, packed.len() as u64, &mut t);
    key(2, 0, &mut t);
    varint(1, &mut t);
    bytes_field(8, name.as_bytes(), name.len() as u64, &mut t);
    let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes_field(9, &raw, raw_len, &mut t);
    t
}

/// A `ModelProto` (ir_version, producer name, one graph) holding these `TensorProto`s.
fn model(tensors: &[Vec<u8>]) -> Vec<u8> {
    let mut g = Vec::new();
    bytes_field(2, b"g", 1, &mut g);
    for t in tensors {
        bytes_field(5, t, t.len() as u64, &mut g);
    }
    let mut m = Vec::new();
    key(1, 0, &mut m);
    varint(6, &mut m);
    bytes_field(2, b"test", 4, &mut m);
    bytes_field(7, &g, g.len() as u64, &mut m);
    m
}

fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("fill-{}-{name}", std::process::id()));
    if let Err(e) = std::fs::write(&path, bytes) {
        panic!("can't write {}: {e}", path.display());
    }
    path
}

#[test]
fn garbage_and_truncated_models_fail_to_load() {
    let dev = best_device();
    // A well-formed model whose graph is not MI-GAN's: two tensors with MI-GAN names, the rest missing.
    let w: Vec<f32> = (0..64 * 4).map(|i| i as f32 * 0.01).collect();
    let b = vec![0.5f32; 64];
    let valid = model(&[
        tensor("model.encoder.b512.fromrgb.weight", &[64, 4, 1, 1], &w, (w.len() * 4) as u64),
        tensor("model.encoder.b512.fromrgb.bias", &[64], &b, (b.len() * 4) as u64),
    ]);
    assert!(valid.len() > 1000, "the truncation below must cut inside the model");
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let random: Vec<u8> = (0..4096)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect();

    for (name, bytes) in [("empty", &[][..]), ("random", &random[..]), ("truncated", &valid[..1000]), ("incomplete", &valid[..])] {
        let path = temp_file(name, bytes);
        let r = MiGan::load(&path, &dev);
        let _ = std::fs::remove_file(&path);
        assert!(r.is_err(), "{name}: a model that isn't MI-GAN must not load");
        if name == "incomplete" {
            assert!(matches!(r, Err(Error::Model(_))), "{name}: a missing tensor is a model error");
        }
    }
    assert!(matches!(MiGan::load(Path::new("/nonexistent/migan.onnx"), &dev), Err(Error::Missing(_))));
}

#[test]
fn read_initializers_rejects_out_of_bounds_lengths() {
    let data = [1.0f32, -2.0, 3.5, 0.25];
    // control: with an honest length the tensor reads back
    let ok = read_initializers(&model(&[tensor("t", &[2, 2], &data, 16)]));
    let ok = match ok {
        Ok(v) => v,
        Err(e) => panic!("a well-formed model must parse: {e}"),
    };
    assert_eq!(ok.len(), 1);
    assert_eq!((ok[0].name.as_str(), ok[0].dims.as_slice(), ok[0].data.as_slice()), ("t", &[2usize, 2][..], &data[..]));

    // the raw data claims a megabyte the buffer doesn't have
    let bad = model(&[tensor("t", &[2, 2], &data, 1 << 20)]);
    assert!(read_initializers(&bad).is_err());
}

// --- the model -------------------------------------------------------------------------------

const SIDE: usize = 512;

/// The model from `LIGHTCRAFT_FILL_DIR`, and the reference output path, or `None` after a skip.
fn model_and_reference() -> Option<(MiGan, PathBuf)> {
    let (Some(dir), Some(reference)) = (std::env::var_os("LIGHTCRAFT_FILL_DIR"), std::env::var_os("LIGHTCRAFT_FILL_REF")) else {
        lightcraft_testkit::skip!(Model, "set LIGHTCRAFT_FILL_DIR and LIGHTCRAFT_FILL_REF (tools/migan_reference.py)");
        return None;
    };
    let path = Path::new(&dir).join(fetch::WEIGHTS_FILE);
    match MiGan::load(&path, &best_device()) {
        Ok(m) => Some((m, PathBuf::from(reference))),
        Err(e) => panic!("can't load {}: {e}", path.display()),
    }
}

/// The synthetic input of `tools/migan_reference.py`, at `w`×`h` (the hole and pattern in
/// 512-grid coordinates): horizontal and vertical ramps in red and green, a blue checkerboard,
/// and a rectangular hole.
fn synthetic(w: usize, h: usize) -> (Vec<[f32; 3]>, Vec<bool>) {
    let mut rgb = Vec::with_capacity(w * h);
    let mut known = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let b = if (x / 32 + y / 32) % 2 == 1 { 255 } else { 40 };
            rgb.push([((x * 255) / 511) as f32 / 255.0, ((y * 255) / 511) as f32 / 255.0, b as f32 / 255.0]);
            known.push(!((192..320).contains(&x) && (160..352).contains(&y)));
        }
    }
    (rgb, known)
}

#[test]
fn migan_matches_the_onnx_reference() {
    let Some((m, reference)) = model_and_reference() else { return };
    let reference = match std::fs::read(&reference) {
        Ok(r) => r,
        Err(e) => panic!("can't read {}: {e}", reference.display()),
    };
    assert_eq!(reference.len(), SIDE * SIDE * 3, "the reference is 512×512 RGB bytes");
    let (rgb, known) = synthetic(SIDE, SIDE);
    let t = Instant::now();
    let out = match m.inpaint(&rgb, &known, SIDE, SIDE) {
        Ok(o) => o,
        Err(e) => panic!("inpaint failed: {e}"),
    };
    let elapsed = t.elapsed();
    assert_eq!(out.len(), SIDE * SIDE);

    // quantized as the ONNX graph does: clip to 0..255, then cast (truncate) to u8
    let (mut sum, mut max, mut n) = (0u64, 0u8, 0u64);
    for (i, (px, &k)) in out.iter().zip(&known).enumerate() {
        if k {
            continue;
        }
        for c in 0..3 {
            let q = (px[c].clamp(0.0, 1.0) * 255.0) as u8;
            let d = q.abs_diff(reference[i * 3 + c]);
            sum += u64::from(d);
            max = max.max(d);
            n += 1;
        }
    }
    let mean = sum as f64 / n as f64;
    eprintln!("MI-GAN vs onnxruntime over {n} hole values: mean {mean:.4}, max {max} levels; inpaint took {elapsed:.2?}");
    assert!(mean <= 2.0, "mean hole difference {mean:.3} levels");
    assert!(max <= 16, "max hole difference {max} levels");
}

#[test]
fn inpaint_keeps_known_pixels() {
    let Some((m, _)) = model_and_reference() else { return };
    // not 512², so the input and the result are both resized
    let (w, h) = (333, 410);
    let (rgb, known) = synthetic(w, h);
    let out = match m.inpaint(&rgb, &known, w, h) {
        Ok(o) => o,
        Err(e) => panic!("inpaint failed: {e}"),
    };
    assert_eq!(out.len(), w * h);
    assert!(out.iter().zip(&rgb).zip(&known).all(|((o, i), &k)| !k || o == i), "known pixels must come back unchanged");
    assert!(out.iter().zip(&rgb).zip(&known).any(|((o, i), &k)| !k && o != i), "the hole must be filled");
}
