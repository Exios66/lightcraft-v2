//! Sneaky Erase: a Remove-tool stroke filled by a learned model (MI-GAN).
//!
//! The model runs once, when the stroke is made or changed. What it made is stored with the spot as
//! a per-channel log ratio to the membrane fill of the stroke's surroundings
//! ([`lightcraft_develop::StoredFill`]), so rendering ([`lightcraft_pipeline::spots`]) never needs it.

use std::path::PathBuf;
use std::sync::Arc;

use lightcraft_color::transfer::{linear_to_srgb, srgb_to_linear};
use lightcraft_develop::{DevelopSettings, MAX_FILL_SIDE, MAX_STORED_FILL_BYTES, Spot, SpotMode, StoredFill};
use lightcraft_fill::Inpaint;
use lightcraft_geom::Point;
use lightcraft_pipeline::{SpotStage, spot_stage_image, spots};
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

/// The model behind Sneaky Erase (loaded from `dir` on first use) and how it is run.
#[derive(Default)]
pub struct Filler {
    /// Where the MI-GAN weights live (set by the app; `None`: no Sneaky Erase model).
    pub dir: Option<PathBuf>,
    /// The user's list of download mirrors (one base URL per line), if any.
    pub mirrors_file: Option<PathBuf>,
    /// Make fills in the background (the desktop app); otherwise commands wait for them.
    pub background: bool,
    model: Option<Arc<dyn Inpaint>>,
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
            let path = dir.join(WEIGHTS_FILE);
            let m = lightcraft_fill::migan::MiGan::load(&path, &lightcraft_fill::best_device())
                .map_err(|e| EngineError::Other(format!("Sneaky Erase model: {e}")))?;
            let m: Arc<dyn Inpaint> = Arc::new(m);
            self.model = Some(m.clone());
            Ok(m)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = dir;
            Err(EngineError::Other("Sneaky Erase is not available in this build".into()))
        }
    }

    #[cfg(test)]
    pub fn set_model_for_tests(&mut self, m: Arc<dyn Inpaint>) {
        self.model = Some(m);
    }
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

/// What the model makes of `spot`'s hole in `stage` (the photo with the spots before it applied),
/// as a ratio to the membrane fill the renderer solves over the same hole. `display_gain` is
/// `2^exposure`: the model sees the picture as it will be shown. `None` when the spot has no hole
/// (or one wider than a stored fill may be), or the model fails.
pub(crate) fn make_fill(model: &dyn Inpaint, stage: &SpotStage, spot: &Spot, display_gain: f32) -> Option<StoredFill> {
    let img = &stage.img;
    let (w, h) = (img.width, img.height);
    let lay = spots::layout(spot, &stage.frame, w, h, stage.ppl)?;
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
    let (hw, hh) = (hx1.checked_sub(hx0)?, hy1.checked_sub(hy0)?);
    if hw == 0 || hh == 0 || hw > MAX_FILL_SIDE || hh > MAX_FILL_SIDE {
        return None;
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
    let rgb: Vec<[f32; 3]> = (0..cw * ch).map(|i| img.get(cx0 + i % cw, cy0 + i / cw).map(|v| linear_to_srgb((v * gain).clamp(0.0, 1.0)))).collect();
    let out = model.inpaint(&rgb, &known, cw, ch).ok().filter(|o| o.len() == cw * ch)?;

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
                let lin = srgb_to_linear(o[c].clamp(0.0, 1.0)) / gain;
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
        return None;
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
    Some(StoredFill::from_log_ratio(model.id(), rect, gw, gh, &grid))
}

impl Session {
    /// Make the model's fill for Sneaky Erase spot `index` of photo `id` and store it with the spot
    /// (one history step). Without the model the spot stays unfilled (it renders as content-aware
    /// Fill).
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
    /// or preset just wrote to: copied spots never carry the source photo's fill). Photos and
    /// spots that need nothing are skipped; a missing model leaves the spots rendering as Fill.
    pub fn fill_pending(&mut self, ids: &[PhotoId]) {
        for id in ids {
            let Some(dd) = self.develop_of(*id) else { continue };
            let pending: Vec<usize> =
                dd.spots.iter().enumerate().filter(|(_, sp)| sp.mode == SpotMode::SneakyErase && sp.fill.is_none()).map(|(i, _)| i).collect();
            for i in pending {
                self.fill_spot(*id, i);
            }
        }
    }

    /// The model's fill for Sneaky Erase spot `index` of `dd` (the working settings of photo `id`,
    /// which need not be stored yet), without writing it: the commands that make the spot put it in
    /// before their one `set_develop`. The fill is `Some` exactly when the outcome is
    /// [`FillOutcome::Filled`].
    pub(crate) fn compute_fill(&mut self, id: PhotoId, dd: &DevelopSettings, index: usize) -> (FillOutcome, Option<StoredFill>) {
        let failed = |why: &str| (FillOutcome::Failed(why.to_string()), None);
        let Some(spot) = dd.spots.get(index).cloned() else { return failed("no such spot") };
        if spot.mode != SpotMode::SneakyErase {
            return failed("the spot is not a Sneaky Erase spot");
        }
        let model = match self.filler.model() {
            Ok(m) => m,
            Err(EngineError::ModelMissing { .. }) => return (FillOutcome::ModelMissing, None),
            Err(e) => return (FillOutcome::Failed(e.to_string()), None),
        };
        let src = match self.source_now(id, SourceLevel::Full) {
            Ok(s) => s,
            Err(e) => return (FillOutcome::Failed(e), None),
        };
        let info = self.source_info(id);
        let long_edge = fill_resolution(src.width, src.height, hole_rect(&spot, src.width, src.height));
        let Some(stage) = spot_stage_image(&src, &info, dd, index, long_edge) else { return failed("no such spot") };
        let gain = dd.light.exposure.clamp(-10.0, 10.0).exp2() as f32;
        let Some(fill) = make_fill(&*model, &stage, &spot, gain) else {
            return failed("Sneaky Erase could not fill this stroke: it has no area on the photo, or the model failed.");
        };
        let others: usize = dd.spots.iter().enumerate().filter(|(i, _)| *i != index).filter_map(|(_, s)| s.fill.as_ref()).map(|f| f.data.len()).sum();
        if others.saturating_add(fill.data.len()) > MAX_STORED_FILL_BYTES {
            return failed("There are too many Sneaky Erase areas on this photo to keep another fill; remove some first.");
        }
        (FillOutcome::Filled, Some(fill))
    }
}
