//! Sneaky Erase: a Remove-tool stroke filled by a learned model (MI-GAN).
//!
//! The model runs once, when the stroke is made or changed. What it made is stored with the spot as
//! a per-channel log ratio to the membrane fill of the stroke's surroundings
//! ([`lightcraft_develop::StoredFill`]), so rendering ([`lightcraft_pipeline::spots`]) never needs it.

#[cfg(not(target_arch = "wasm32"))]
mod worker;

use std::path::PathBuf;
use std::sync::Arc;

use lightcraft_color::transfer::{linear_to_srgb, srgb_to_linear};
use lightcraft_develop::{DevelopSettings, MAX_FILL_SIDE, MAX_STORED_FILL_BYTES, Spot, SpotMode, StoredFill};
use lightcraft_fill::Inpaint;
use lightcraft_geom::Point;
use lightcraft_pipeline::{SourceInfo, SpotStage, spot_stage_image, spots};
use lightcraft_raster::Rgb32f;
use serde_json::{Value, json};

use crate::media::SourceLevel;
use crate::{AiModel, EngineError, PhotoId, Session};

/// Side of the crop the model sees, over the hole's longer side (tuned in plan 2).
pub const CONTEXT: f64 = 3.0;
/// How far the hole is grown (px at model scale) so the model repaints the stroke's soft edge too.
const HOLE_DILATE: usize = 2;
/// The weights' file name (the web build has none).
#[cfg(not(target_arch = "wasm32"))]
const WEIGHTS_FILE: &str = lightcraft_fill::fetch::WEIGHTS_FILE;
#[cfg(target_arch = "wasm32")]
const WEIGHTS_FILE: &str = "migan.onnx";
/// The model's download size, licence and where to read it (the download itself is native only).
#[cfg(not(target_arch = "wasm32"))]
pub use lightcraft_fill::fetch::{LICENSE_NAME, LICENSE_URL, MODEL_BYTES};
#[cfg(target_arch = "wasm32")]
pub const MODEL_BYTES: u64 = 29_546_882;
#[cfg(target_arch = "wasm32")]
pub const LICENSE_NAME: &str = "MIT (Picsart AI Research)";
#[cfg(target_arch = "wasm32")]
pub const LICENSE_URL: &str = "https://github.com/Picsart-AI-Research/MI-GAN/blob/main/LICENSE-WEIGHTS";
/// Why a stroke has no fill when the photo's other fills leave no room for one.
const TOO_MANY: &str = "There are too many Sneaky Erase areas on this photo to keep another fill; remove some first.";
/// Why a stroke has no fill when it covers nothing the model can fill.
const NO_AREA: &str = "Sneaky Erase could not fill this stroke: it has no area on the photo, or it is larger than a fill can be.";
/// Added to both sides of the ratio, so black does not make it infinite.
const EPS: f32 = 1e-4;

/// What [`Session::fill_spot`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FillOutcome {
    /// The fill is stored with the spot.
    Filled,
    /// A worker is making it; the spot renders as content-aware Fill until then.
    Queued,
    /// The model is not installed: the spot stays and renders as content-aware Fill.
    ModelMissing,
    Failed(String),
}

impl FillOutcome {
    /// `{fill: "filled" | "queued" | "modelMissing" | "failed", message?}` for command results.
    pub fn to_json(&self, session: &Session) -> Value {
        match self {
            Self::Filled => json!({"fill": "filled"}),
            Self::Queued => json!({"fill": "queued"}),
            Self::ModelMissing => {
                let msg = session.filler.require_model().err().map(|e| e.to_string()).unwrap_or_default();
                json!({"fill": "modelMissing", "message": msg})
            }
            Self::Failed(msg) => json!({"fill": "failed", "message": msg}),
        }
    }
}

/// The model behind Sneaky Erase (loaded from `dir` on first use), how it is run, and the fills
/// queued for the worker.
#[derive(Default)]
pub struct Filler {
    /// Where the MI-GAN weights live (set by the app; `None`: no Sneaky Erase model).
    pub dir: Option<PathBuf>,
    /// The user's list of download mirrors (one base URL per line), if any.
    pub mirrors_file: Option<PathBuf>,
    /// Make fills in the background and apply them in [`Session::fill_poll`] (the desktop app);
    /// otherwise commands make them before they return (CLI, MCP, tests).
    pub background: bool,
    model: Option<Arc<dyn Inpaint>>,
    #[cfg(not(target_arch = "wasm32"))]
    worker: worker::Worker,
    #[cfg(not(target_arch = "wasm32"))]
    download: crate::download::Downloader,
    /// The activity-stack entry that shows the queue while it is not empty.
    #[cfg(not(target_arch = "wasm32"))]
    task: Option<crate::activity::TaskGuard>,
    /// Set by the entry's cancel button: the next poll drops the queue.
    #[cfg(not(target_arch = "wasm32"))]
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

impl Filler {
    /// Whether this build can run the model at all.
    pub const AVAILABLE: bool = cfg!(not(target_arch = "wasm32"));

    /// Whether the model is ready to run (loaded, or its weights are in place).
    pub fn installed(&self) -> bool {
        if self.model.is_some() {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = &self.dir {
            return lightcraft_fill::fetch::is_model_dir(dir);
        }
        false
    }

    /// The model folder, if the model is there; otherwise [`EngineError::ModelMissing`].
    pub fn require_model(&self) -> crate::Result<PathBuf> {
        if !Self::AVAILABLE {
            return Err(EngineError::Other("Sneaky Erase is not available in this build".into()));
        }
        if self.installed() {
            return Ok(self.dir.clone().unwrap_or_default());
        }
        let msg = match &self.dir {
            Some(dir) => {
                format!("The Sneaky Erase model is not installed. Put {} in {} to turn it on.", WEIGHTS_FILE, dir.display())
            }
            None => "The Sneaky Erase model is not installed.".to_string(),
        };
        Err(EngineError::ModelMissing { model: AiModel::FillModel, msg })
    }

    /// The model, loaded on first use and kept.
    pub fn model(&mut self) -> crate::Result<Arc<dyn Inpaint>> {
        if let Some(m) = &self.model {
            return Ok(m.clone());
        }
        let dir = self.require_model()?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let m = load_model(&dir).map_err(EngineError::Other)?;
            self.model = Some(m.clone());
            Ok(m)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = dir;
            Err(EngineError::Other("Sneaky Erase is not available in this build".into()))
        }
    }

    /// Fills queued or running in the worker.
    pub fn queued(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        return self.worker.pending();
        #[cfg(target_arch = "wasm32")]
        0
    }

    /// Whether fills are queued or running.
    pub fn busy(&self) -> bool {
        self.queued() > 0
    }

    /// Whether the worker holds the model in memory (it is unloaded after a while without use).
    pub fn loaded(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.model.is_some() || self.worker.loaded();
        #[cfg(target_arch = "wasm32")]
        false
    }

    /// Where the model is downloaded from, in order (the user's mirrors first).
    pub fn mirrors(&self) -> Vec<String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let env = std::env::var(lightcraft_fill::fetch::MIRRORS_ENV).ok();
            lightcraft_fill::fetch::mirrors(env.as_deref(), self.mirrors_file.as_deref())
        }
        #[cfg(target_arch = "wasm32")]
        Vec::new()
    }

    /// The model download's state.
    pub fn download_status(&self) -> crate::segment::DownloadStatus {
        #[cfg(not(target_arch = "wasm32"))]
        return self.download.status().into();
        #[cfg(target_arch = "wasm32")]
        crate::segment::DownloadStatus::default()
    }

    /// Start downloading the model (on a background thread; see `fill.model.download`).
    /// `Ok(false)` when it is installed or downloading already.
    pub fn start_download(&self, activity: &crate::activity::Activity) -> Result<bool, String> {
        if !Self::AVAILABLE {
            return Err("Sneaky Erase is not available in this build".into());
        }
        let dir = self.dir.clone().ok_or("no folder is set for the Sneaky Erase model")?;
        if self.installed() {
            return Ok(false);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mirrors = self.mirrors();
            if mirrors.is_empty() {
                return Err(format!(
                    "no download location is configured for the Sneaky Erase model in this build (set {}, or put {WEIGHTS_FILE} in the model folder yourself)",
                    lightcraft_fill::fetch::MIRRORS_ENV
                ));
            }
            self.download.start(lightcraft_fill::fetch::FILES, mirrors, dir, lightcraft_fill::fetch::Options::default(), activity, "Sneaky Erase")
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (dir, activity);
            Ok(false)
        }
    }

    /// Stop a running download (its partial files stay, to resume). False when none runs.
    pub fn cancel_download(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.download.cancel();
        #[cfg(target_arch = "wasm32")]
        false
    }

    #[cfg(test)]
    pub fn set_model_for_tests(&mut self, m: Arc<dyn Inpaint>) {
        self.model = Some(m);
    }
}

/// Load the MI-GAN weights from `dir`.
#[cfg(not(target_arch = "wasm32"))]
fn load_model(dir: &std::path::Path) -> Result<Arc<dyn Inpaint>, String> {
    let m = lightcraft_fill::migan::MiGan::load(&dir.join(WEIGHTS_FILE), &lightcraft_fill::best_device())
        .map_err(|e| format!("Sneaky Erase model: {e}"))?;
    Ok(Arc::new(m))
}

/// The `long_edge` to render the spot stage at: the largest value at most `max(native_w, native_h)`
/// at which the hole (`hole`: its normalized rect) is at most [`MAX_FILL_SIDE`] px on its longer side.
pub(crate) fn fill_resolution(native_w: usize, native_h: usize, hole: [f64; 4]) -> usize {
    let long = native_w.max(native_h).max(1);
    // the hole's longer side, as a fraction of the long edge
    let frac = ((hole[2] - hole[0]) * native_w as f64 / long as f64).max((hole[3] - hole[1]) * native_h as f64 / long as f64);
    if !frac.is_finite() || frac <= 0.0 {
        return long;
    }
    // (a few px of room for rounding the hole's edges outwards)
    let limit = ((MAX_FILL_SIDE - 4) as f64 / frac).floor();
    (limit.min(long as f64) as usize).max(1)
}

/// The normalized rect `spot`'s stroke covers (centres ± radius), for [`fill_resolution`].
fn hole_rect(spot: &Spot, native_w: usize, native_h: usize) -> [f64; 4] {
    let long = native_w.max(native_h).max(1) as f64;
    let size = if spot.size.is_finite() { spot.size.clamp(0.0, 2.0) } else { 2.0 };
    let (rx, ry) = (size * long / native_w.max(1) as f64, size * long / native_h.max(1) as f64);
    let mut r = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in &spot.points {
        let (x, y) = if p.x.is_finite() && p.y.is_finite() { (p.x, p.y) } else { (0.5, 0.5) };
        r = [r[0].min(x - rx), r[1].min(y - ry), r[2].max(x + rx), r[3].max(y + ry)];
    }
    if r[0] > r[2] {
        return [0.0, 0.0, 1.0, 1.0];
    }
    [r[0].clamp(0.0, 1.0), r[1].clamp(0.0, 1.0), r[2].clamp(0.0, 1.0), r[3].clamp(0.0, 1.0)]
}

/// `mask` grown by `n` pixels (a square structuring element).
fn dilate(mask: &[bool], w: usize, h: usize, n: usize) -> Vec<bool> {
    let pass = |src: &[bool], horizontal: bool| -> Vec<bool> {
        let mut out = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let (len, at) = if horizontal { (w, x) } else { (h, y) };
                let (lo, hi) = (at.saturating_sub(n), (at + n).min(len - 1));
                out[y * w + x] = (lo..=hi).any(|k| if horizontal { src[y * w + k] } else { src[k * w + x] });
            }
        }
        out
    };
    pass(&pass(mask, true), false)
}

/// A high percentile of `values` (the brightest few are left out, so one specular glint does not
/// darken everything the model sees); 0 when there are none.
fn crop_peak(values: impl Iterator<Item = f32>) -> f32 {
    let mut v: Vec<f32> = values.filter(|v| v.is_finite()).collect();
    if v.is_empty() {
        return 0.0;
    }
    let k = (v.len() - 1) * 99 / 100;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// What the model makes of `spot`'s hole in `stage` (the photo with the spots before it applied),
/// as a ratio to the membrane fill the renderer solves over the same hole. `display_gain` is
/// `2^exposure`: the model sees the picture as it will be shown. Why not, when the spot has no hole
/// (or one wider than a stored fill may be), or the model fails (its error text is kept).
pub(crate) fn make_fill(model: &dyn Inpaint, stage: &SpotStage, spot: &Spot, display_gain: f32) -> Result<StoredFill, String> {
    let img = &stage.img;
    let (w, h) = (img.width, img.height);
    let lay = spots::layout(spot, &stage.frame, w, h, stage.ppl).ok_or(NO_AREA)?;
    let in_hole = |x: usize, y: usize| {
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        lay.pts.iter().any(|p| ((px - p.0).powi(2) + (py - p.1).powi(2)).sqrt() < lay.r)
    };
    // the hole's bounding box (the render's hole lies inside the layout's box)
    let (mut hx0, mut hy0, mut hx1, mut hy1) = (usize::MAX, usize::MAX, 0, 0);
    for y in lay.by..lay.by + lay.bh {
        for x in lay.bx..lay.bx + lay.bw {
            if in_hole(x, y) {
                (hx0, hy0, hx1, hy1) = (hx0.min(x), hy0.min(y), hx1.max(x + 1), hy1.max(y + 1));
            }
        }
    }
    let (hw, hh) = (hx1.checked_sub(hx0).ok_or(NO_AREA)?, hy1.checked_sub(hy0).ok_or(NO_AREA)?);
    if hw == 0 || hh == 0 || hw > MAX_FILL_SIDE || hh > MAX_FILL_SIDE {
        return Err(NO_AREA.into());
    }
    let gain = display_gain.max(1e-6);

    // a square crop CONTEXT times the hole, centred on it and kept inside the image
    let side = ((CONTEXT * hw.max(hh) as f64).ceil() as usize).max(hw.max(hh));
    let (cw, ch) = (side.min(w), side.min(h));
    let cx0 = ((hx0 + hx1) / 2).saturating_sub(cw / 2).min(w - cw);
    let cy0 = ((hy0 + hy1) / 2).saturating_sub(ch / 2).min(h - ch);
    let hole: Vec<bool> = (0..cw * ch).map(|i| in_hole(cx0 + i % cw, cy0 + i / cw)).collect();
    let unknown = dilate(&hole, cw, ch, HOLE_DILATE);
    let known: Vec<bool> = unknown.iter().map(|u| !u).collect();
    // The model takes display values up to white. Surroundings brighter than that (a highlight, a
    // bright sky) are scaled down by `norm` first and its output scaled back up, so the fill is as
    // bright as its ring instead of clipped to white.
    let pixel = |i: usize| img.get(cx0 + i % cw, cy0 + i / cw).map(|v| v * gain);
    let norm = crop_peak((0..cw * ch).filter(|i| known[*i]).map(|i| pixel(i).into_iter().fold(0.0, f32::max))).max(1.0);
    let rgb: Vec<[f32; 3]> = (0..cw * ch).map(|i| pixel(i).map(|v| linear_to_srgb((v / norm).clamp(0.0, 1.0)))).collect();
    let out = model.inpaint(&rgb, &known, cw, ch).map_err(|e| {
        log::warn!("Sneaky Erase: the model failed: {e}");
        format!("The Sneaky Erase model failed: {e}")
    })?;
    if out.len() != cw * ch {
        log::warn!("Sneaky Erase: the model returned {} pixels for a {cw} x {ch} crop", out.len());
        return Err("The Sneaky Erase model returned an image of the wrong size.".into());
    }

    // the membrane the renderer will solve: over its box, with the stroke as the hole
    let (bx, by, bw, bh) = (lay.bx, lay.by, lay.bw, lay.bh);
    let flat: Vec<f32> = (0..bw * bh).flat_map(|i| img.get(bx + i % bw, by + i / bw)).collect();
    let box_hole: Vec<bool> = (0..bw * bh).map(|i| in_hole(bx + i % bw, by + i / bw)).collect();
    let membrane = lightcraft_inpaint::membrane_fill(bw, bh, 3, &flat, &box_hole);

    // the ratio at every pixel of the hole's box, on the stage
    let mut ratio = Vec::with_capacity(hw * hh);
    for y in hy0..hy1 {
        for x in hx0..hx1 {
            let o = out[(y - cy0) * cw + (x - cx0)];
            let m = (y - by) * bw + (x - bx);
            ratio.push(std::array::from_fn(|c| {
                let lin = srgb_to_linear(o[c].clamp(0.0, 1.0)) * norm / gain;
                ((lin + EPS) / (membrane[m * 3 + c] + EPS)).log2()
            }));
        }
    }

    // The renderer maps each output pixel back to normalized coordinates and reads the grid there,
    // so the grid lies on the normalized axes: cell (i, j) is centred on
    // `rect.x0 + (i + 0.5) / w * (rect.x1 - rect.x0)` (likewise y). Under a rotation that is not
    // the stage's pixel grid, so each cell is sampled from the stage ratio through the frame.
    let (to_norm, to_out) = (stage.frame.out_to_norm(w, h), stage.frame.norm_to_out(w, h));
    let mut rect = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for y in hy0..hy1 {
        for x in hx0..hx1 {
            if in_hole(x, y) {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = to_norm.apply(Point::new((x + dx) as f64, (y + dy) as f64));
                    rect = [rect[0].min(p.x), rect[1].min(p.y), rect[2].max(p.x), rect[3].max(p.y)];
                }
            }
        }
    }
    if !rect.iter().all(|v| v.is_finite()) || rect[2] <= rect[0] || rect[3] <= rect[1] {
        return Err(NO_AREA.into());
    }
    // as many cells as the box has pixels along each normalized axis
    let (ex, ey) = (to_norm.apply(Point::new(1.0, 0.0)), to_norm.apply(Point::new(0.0, 1.0)));
    let o = to_norm.apply(Point::new(0.0, 0.0));
    let (px, py) = ((ex.x - o.x).hypot(ex.y - o.y), (ey.x - o.x).hypot(ey.y - o.y));
    let cells = |extent: f64, pitch: f64| if pitch > 0.0 { ((extent / pitch).ceil() as usize).clamp(1, MAX_FILL_SIDE) } else { 1 };
    let (gw, gh) = (cells(rect[2] - rect[0], px), cells(rect[3] - rect[1], py));
    let at = |ix: isize, iy: isize| -> [f32; 3] {
        if ix < 0 || iy < 0 || ix >= hw as isize || iy >= hh as isize { [0.0; 3] } else { ratio[iy as usize * hw + ix as usize] }
    };
    let mut grid = Vec::with_capacity(gw * gh);
    for j in 0..gh {
        for i in 0..gw {
            let n = Point::new(
                rect[0] + (i as f64 + 0.5) / gw as f64 * (rect[2] - rect[0]),
                rect[1] + (j as f64 + 0.5) / gh as f64 * (rect[3] - rect[1]),
            );
            let p = to_out.apply(n);
            // (ratio pixel centres sit at +0.5)
            let (fx, fy) = (p.x - 0.5 - hx0 as f64, p.y - 0.5 - hy0 as f64);
            let (x0, y0) = (fx.floor(), fy.floor());
            let (tx, ty) = ((fx - x0) as f32, (fy - y0) as f32);
            let (x0, y0) = (x0 as isize, y0 as isize);
            let (a, b, c, d) = (at(x0, y0), at(x0 + 1, y0), at(x0, y0 + 1), at(x0 + 1, y0 + 1));
            grid.push(std::array::from_fn(|k| (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty));
        }
    }
    Ok(StoredFill::from_log_ratio(model.id(), rect, gw, gh, &grid))
}

/// The model's fill for spot `index` of `settings` on a photo whose source is `src`: renders the stage
/// the model sees, runs it, and refuses a fill over `budget` bytes. Runs on the calling thread or the
/// worker's.
pub(crate) fn fill_from(
    model: &dyn Inpaint,
    src: &Rgb32f,
    info: &SourceInfo,
    settings: &DevelopSettings,
    index: usize,
    budget: usize,
) -> Result<StoredFill, String> {
    let spot = settings.spots.get(index).ok_or("no such spot")?;
    let long_edge = fill_resolution(src.width, src.height, hole_rect(spot, src.width, src.height));
    let stage = spot_stage_image(src, info, settings, index, long_edge).ok_or("no such spot")?;
    let gain = settings.light.exposure.clamp(-10.0, 10.0).exp2() as f32;
    let fill = make_fill(model, &stage, spot, gain)?;
    if fill.data.len() > budget {
        return Err(TOO_MANY.into());
    }
    Ok(fill)
}

/// Whether settings JSON `partial` (what a paste, sync or preset writes) brings Sneaky Erase spots,
/// which [`Session::fill_pending`] then fills on the photos it was written to.
pub(crate) fn brings_sneaky_spots(partial: &Value) -> bool {
    let sneaky = serde_json::to_value(SpotMode::SneakyErase).unwrap_or_default();
    partial.get("spots").and_then(Value::as_array).is_some_and(|spots| spots.iter().any(|sp| sp.get("mode") == Some(&sneaky)))
}

/// What [`Session::fill_pending`] made of the spots it found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FillSummary {
    pub filled: usize,
    pub queued: usize,
    pub model_missing: usize,
    pub failed: usize,
    /// Why the first spot that was not filled or queued was not.
    pub message: Option<String>,
}

impl FillSummary {
    /// Spots that needed a fill.
    pub fn total(&self) -> usize {
        self.filled + self.queued + self.model_missing + self.failed
    }

    /// Add `fills: {filled, queued, modelMissing, failed, message?}` to the command result `out`
    /// when any spot needed a fill (a null result becomes an object).
    pub fn merge_into(&self, out: &mut Value) {
        if self.total() == 0 {
            return;
        }
        let mut f = json!({"filled": self.filled, "queued": self.queued, "modelMissing": self.model_missing, "failed": self.failed});
        if let Some(m) = &self.message {
            f["message"] = json!(m);
        }
        if out.is_null() {
            *out = json!({});
        }
        if let Some(o) = out.as_object_mut() {
            o.insert("fills".into(), f);
        }
    }
}

impl Session {
    /// Make the model's fill for Sneaky Erase spot `index` of photo `id` and store it with the spot
    /// (one history step; in background mode the fill is queued and [`Session::fill_poll`] stores
    /// it). Without the model the spot stays unfilled (it renders as content-aware Fill).
    pub fn fill_spot(&mut self, id: PhotoId, index: usize) -> FillOutcome {
        let Some(dd) = self.develop_of(id) else { return FillOutcome::Failed("no such photo".into()) };
        let (outcome, fill) = self.compute_fill(id, &dd, index);
        let Some(fill) = fill else { return outcome };
        let mut next = (*dd).clone();
        next.spots[index].fill = Some(fill);
        match self.set_develop(id, next, "Sneaky Erase") {
            Ok(()) => outcome,
            Err(e) => FillOutcome::Failed(e.to_string()),
        }
    }

    /// Fill every Sneaky Erase spot that has no fill yet on each of `ids` (the photos a paste, sync
    /// or preset that brought Sneaky Erase spots just wrote to, [`brings_sneaky_spots`]: copied
    /// spots never carry the source photo's fill). Photos and
    /// spots that need nothing are skipped; a missing model leaves the spots rendering as Fill.
    /// What happened is in the summary, for the command's result.
    pub fn fill_pending(&mut self, ids: &[PhotoId]) -> FillSummary {
        let mut summary = FillSummary::default();
        for id in ids {
            let Some(dd) = self.develop_of(*id) else { continue };
            let pending: Vec<usize> =
                dd.spots.iter().enumerate().filter(|(_, sp)| sp.mode == SpotMode::SneakyErase && sp.fill.is_none()).map(|(i, _)| i).collect();
            for i in pending {
                let outcome = self.fill_spot(*id, i);
                match &outcome {
                    FillOutcome::Filled => summary.filled += 1,
                    FillOutcome::Queued => summary.queued += 1,
                    FillOutcome::ModelMissing => summary.model_missing += 1,
                    FillOutcome::Failed(_) => summary.failed += 1,
                }
                if summary.message.is_none() && !matches!(outcome, FillOutcome::Filled | FillOutcome::Queued) {
                    summary.message = outcome.to_json(self).get("message").and_then(Value::as_str).map(str::to_string);
                }
            }
        }
        summary
    }

    /// The model's fill for Sneaky Erase spot `index` of `dd` (the working settings of photo `id`,
    /// which need not be stored yet), without writing it: the commands that make the spot put it in
    /// before their one `set_develop`. The fill is `Some` exactly when the outcome is
    /// [`FillOutcome::Filled`]; in background mode the outcome is [`FillOutcome::Queued`] and
    /// [`Session::fill_poll`] stores the fill later.
    pub(crate) fn compute_fill(&mut self, id: PhotoId, dd: &DevelopSettings, index: usize) -> (FillOutcome, Option<StoredFill>) {
        let failed = |why: &str| (FillOutcome::Failed(why.to_string()), None);
        let Some(spot) = dd.spots.get(index).cloned() else { return failed("no such spot") };
        if spot.mode != SpotMode::SneakyErase {
            return failed("the spot is not a Sneaky Erase spot");
        }
        match self.filler.require_model() {
            Ok(_) => {}
            Err(EngineError::ModelMissing { .. }) => return (FillOutcome::ModelMissing, None),
            Err(e) => return (FillOutcome::Failed(e.to_string()), None),
        }
        // what the photo's other fills leave of its budget: a fill that cannot be kept is not made
        let others: usize = dd.spots.iter().enumerate().filter(|(i, _)| *i != index).filter_map(|(_, s)| s.fill.as_ref()).map(|f| f.data.len()).sum();
        let budget = MAX_STORED_FILL_BYTES.saturating_sub(others);
        if budget == 0 {
            return failed(TOO_MANY);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.filler.background {
            // (the worker decodes the photo: a paste onto a burst neither freezes this thread nor
            // keeps every decoded photo while its job waits)
            let Some(photo) = self.catalog.photo(id).cloned() else { return failed("no such photo") };
            let job = worker::Job {
                photo: id,
                index,
                spot,
                source: self.media.source_ref(&photo, SourceLevel::Full),
                info: self.source_info(id),
                settings: dd.clone(),
                model: self.filler.model.clone(),
                dir: self.filler.dir.clone(),
                budget,
                epoch: 0,
                generation: 0,
                reply: self.filler.worker.reply(),
            };
            return match self.filler.worker.submit(job) {
                Ok(()) => (FillOutcome::Queued, None),
                Err(e) => (FillOutcome::Failed(e), None),
            };
        }
        let src = match self.source_now(id, SourceLevel::Full) {
            Ok(s) => s,
            Err(e) => return (FillOutcome::Failed(e), None),
        };
        let info = self.source_info(id);
        // (on the calling thread: nobody waits on a worker where nothing polls)
        let model = match self.filler.model() {
            Ok(m) => m,
            Err(e) => {
                log::warn!("Sneaky Erase: {e}");
                return (FillOutcome::Failed(e.to_string()), None);
            }
        };
        match fill_from(&*model, &src, &info, dd, index, budget) {
            Ok(fill) => (FillOutcome::Filled, Some(fill)),
            Err(e) => (FillOutcome::Failed(e), None),
        }
    }

    /// Apply the fills the worker has made since the last call: each is one history step
    /// ("Sneaky Erase"), and only if the photo still has the Sneaky Erase spot it was made for (same
    /// points, size and mode, at any index); otherwise it is dropped. Keeps one activity-stack
    /// entry while fills are queued (its cancel drops the queue). Call it every frame.
    pub fn fill_poll(&mut self) -> crate::segment::Polled {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut polled = crate::segment::Polled::default();
            if self.filler.cancel.swap(false, std::sync::atomic::Ordering::SeqCst) {
                self.filler.worker.clear();
            }
            // (pending first: a job replies before it stops counting, so every job that no longer counts has
            // its outcome in the channel by the time it is taken)
            let n = self.filler.worker.pending();
            for o in self.filler.worker.take_results() {
                self.apply_fill(o, &mut polled);
            }
            if n == 0 {
                self.filler.task = None;
            } else {
                let task = self
                    .filler
                    .task
                    .get_or_insert_with(|| self.activity.start("fill", "Sneaky Erase", crate::activity::Cancel::Flag(self.filler.cancel.clone())));
                task.detail(&format!("{n} {} left", if n == 1 { "area" } else { "areas" }));
            }
            polled
        }
        #[cfg(target_arch = "wasm32")]
        crate::segment::Polled::default()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn apply_fill(&mut self, o: worker::Outcome, polled: &mut crate::segment::Polled) {
        let fill = match o.result {
            Ok(Some(f)) => f,
            Ok(None) => return,
            Err(e) => {
                // (only if the stroke is still there: a message about a deleted one is noise)
                if self.fill_target(&o.photo, &o.spot).is_some() {
                    polled.messages.push(e);
                }
                return;
            }
        };
        let Some((dd, index)) = self.fill_target(&o.photo, &o.spot) else { return };
        let mut next = (*dd).clone();
        let others: usize =
            next.spots.iter().enumerate().filter(|(i, _)| *i != index).filter_map(|(_, s)| s.fill.as_ref()).map(|f| f.data.len()).sum();
        if others.saturating_add(fill.data.len()) > MAX_STORED_FILL_BYTES {
            return polled.messages.push(TOO_MANY.into());
        }
        next.spots[index].fill = Some(fill);
        match self.set_develop(o.photo, next, "Sneaky Erase") {
            Ok(()) => polled.changed = true,
            Err(e) => polled.messages.push(e.to_string()),
        }
    }

    /// The photo's settings and where `spot` (a Sneaky Erase spot: its points, size and mode) is in
    /// them now, at whatever index (strokes before it may have been deleted, or a step undone): the
    /// first such spot without a fill, else the first such spot.
    #[cfg(not(target_arch = "wasm32"))]
    fn fill_target(&self, photo: &PhotoId, spot: &Spot) -> Option<(Arc<DevelopSettings>, usize)> {
        let dd = self.develop_of(*photo)?;
        let same = |now: &Spot| now.mode == SpotMode::SneakyErase && now.mode == spot.mode && now.points == spot.points && now.size == spot.size;
        let index = dd.spots.iter().position(|now| same(now) && now.fill.is_none()).or_else(|| dd.spots.iter().position(same))?;
        Some((dd, index))
    }
}
