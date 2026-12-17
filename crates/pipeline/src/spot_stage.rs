//! The image as a spot sees it: the uncropped frame after geometry and the scene-linear stage,
//! with only the spots before it applied (what a Sneaky Erase fill is computed from and against).

use lightcraft_develop::DevelopSettings;
use lightcraft_raster::Rgb32f;

use crate::{RenderRequest, SourceInfo, geometry};

/// The uncropped frame at some size, ready for a spot.
pub struct SpotStage {
    pub img: Rgb32f,
    pub frame: geometry::Frame,
    /// Output pixels per long-edge unit.
    pub ppl: f64,
}

/// The **uncropped** frame at `long_edge`, after geometry and the scene-linear stage
/// ([`crate::lin_cpu`]), with only `s.spots[..upto]` applied, no red eye, and nothing after
/// (no exposure, tone or colour). `None` if `upto > s.spots.len()`. Under signed noise
/// ([`crate::Plan::signed_nr`]) the earlier spots heal as the render heals them, and the stage is
/// then clamped to black, as the render clamps it after noise reduction.
pub fn spot_stage_image(src: &Rgb32f, info: &SourceInfo, s: &DevelopSettings, upto: usize, long_edge: usize) -> Option<SpotStage> {
    if upto > s.spots.len() {
        return None;
    }
    let mut cut = s.clone();
    cut.spots.truncate(upto);
    cut.red_eye.clear();
    let req = RenderRequest { apply_crop: false, ..RenderRequest::fit(long_edge.max(1), long_edge.max(1)) };
    let effective = cut.effective();
    let rendition = crate::settings_for(&effective, &req);
    let plan = crate::plan(src, info, &rendition, &req);
    let mut img = plan.frame.sample(src, plan.w, plan.h);
    crate::lin_cpu(&mut img, info, &plan, crate::black_noise(src, info, &plan));
    if plan.signed_nr {
        crate::local::clamp_after_nr(&mut img);
    }
    Some(SpotStage { img, frame: plan.frame, ppl: plan.px_per_long })
}
