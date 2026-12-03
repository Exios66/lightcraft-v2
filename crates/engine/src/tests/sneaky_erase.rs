//! Sneaky Erase: a stroke is filled by the model once and the fill is stored with the spot.

use std::sync::Arc;

use lightcraft_fill::{Error, Inpaint};
use serde_json::json;

use crate::fill::Filler;
use crate::{AiModel, ErrorKind, Session};

/// A model that writes black and white vertical stripes (period 4 px) into the hole.
struct Stripes;

impl Inpaint for Stripes {
    fn id(&self) -> &str {
        "stripes"
    }

    fn inpaint(&self, rgb: &[[f32; 3]], known: &[bool], w: usize, _h: usize) -> Result<Vec<[f32; 3]>, Error> {
        Ok(rgb
            .iter()
            .zip(known)
            .enumerate()
            .map(|(i, (p, k))| {
                if *k {
                    *p
                } else if (i % w / 2).is_multiple_of(2) {
                    [0.0; 3]
                } else {
                    [1.0; 3]
                }
            })
            .collect())
    }
}

fn with_stripes() -> Session {
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Stripes));
    s
}

fn spots(s: &Session) -> Vec<lightcraft_develop::Spot> {
    s.develop_of(s.active().unwrap()).unwrap().spots.clone()
}

/// The variance of the luma of the rendered pixels within `frac` of the photo's width from `(x, y)`.
fn variance_at(s: &mut Session, (x, y): (f64, f64), frac: f64) -> f64 {
    let id = s.active().unwrap();
    let img = s.render_now(id, 800, 800).unwrap().image;
    let (cx, cy, r) = (x * img.width as f64, y * img.height as f64, frac * img.width as f64);
    let mut v = Vec::new();
    for py in 0..img.height {
        for px in 0..img.width {
            if (px as f64 + 0.5 - cx).hypot(py as f64 + 0.5 - cy) < r {
                let p = img.get(px, py);
                v.push((f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0);
            }
        }
    }
    assert!(!v.is_empty());
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / v.len() as f64
}

#[test]
fn a_sneaky_erase_stroke_stores_a_fill() {
    let mut s = with_stripes();
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "filled", "{r}");
    let sp = &spots(&s)[0];
    assert_eq!(sp.fill.as_ref().map(|f| f.model.as_str()), Some("stripes"));
    let sneaky = variance_at(&mut s, (0.5, 0.5), 0.02);

    let mut f = with_stripes();
    f.execute("spot.add", &json!({"mode": "fill", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let classical = variance_at(&mut f, (0.5, 0.5), 0.02);
    assert!(sneaky > classical, "stripes {sneaky} vs content-aware {classical}");
}

#[test]
fn without_the_model_the_spot_stays_and_says_so() {
    let dir = std::env::temp_dir().join(format!("lc-fill-engine-empty-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = Session::with_demo();
    s.filler.dir = Some(dir);
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "modelMissing", "{r}");
    assert!(r["message"].as_str().is_some_and(|m| !m.is_empty()), "{r}");
    let all = spots(&s);
    assert_eq!(all.len(), 1);
    assert!(all[0].fill.is_none());
    // (Task 7's `spot.refill` raises this same error)
    let e = s.filler.require_model().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::ModelMissing(AiModel::FillModel));
    assert!(e.to_string().contains("The Sneaky Erase model is not installed"), "{e}");
}

#[test]
fn a_stored_fill_renders_the_same_without_the_model() {
    let mut s = with_stripes();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.4, 0.5]], "size": 0.03})).unwrap();
    let id = s.active().unwrap();
    let with = s.render_now(id, 600, 600).unwrap().image;
    s.filler = Filler::default();
    let without = s.render_now(id, 600, 600).unwrap().image;
    assert!(with == without, "the render read the model");
}

#[test]
fn a_stored_fill_survives_a_sidecar_round_trip() {
    let mut s = with_stripes();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.4, 0.5]], "size": 0.03})).unwrap();
    let id = s.active().unwrap();
    let p = (**s.catalog.photo(id).unwrap()).clone();
    assert!(spots(&s)[0].fill.is_some());
    let packet = crate::sidecar::sidecar_packet(&p, &s.catalog);
    let sc = crate::sidecar::parse_sidecar(&packet, crate::crs::Target::for_photo(&p)).unwrap();
    let mut q = p.clone();
    q.develop = Default::default();
    assert!(crate::sidecar::merge_into(&mut q, &sc, "now"));
    assert_eq!(q.develop.spots.len(), 1);
    assert_eq!(q.develop.spots[0].fill, p.develop.spots[0].fill);
}

#[test]
fn a_corner_spot_on_a_small_photo_fills_its_hole() {
    let mut s = with_stripes();
    let id = s.catalog.photos().min_by_key(|p| u64::from(p.width) * u64::from(p.height)).unwrap().id;
    s.selection = crate::Selection::single(id);
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.01, 0.01]], "size": 0.2})).unwrap();
    assert_eq!(r["fill"], "filled", "{r}");
    let f = spots(&s)[0].fill.clone().unwrap();
    assert!(f.rect[0] <= 0.01 && f.rect[1] <= 0.01 && f.rect[2] >= 0.01 && f.rect[3] >= 0.01, "{:?}", f.rect);
}

#[test]
fn undo_after_a_sneaky_erase_removes_the_spot() {
    let mut s = with_stripes();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert!(spots(&s)[0].fill.is_some());
    s.execute("edit.undo", &json!({})).unwrap();
    assert!(spots(&s).is_empty(), "one undo takes the whole stroke back");
    // moving the stroke is one step too
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    s.execute("spot.update", &json!({"move": [0.1, 0.0]})).unwrap();
    assert!(spots(&s)[0].fill.is_some());
    s.execute("edit.undo", &json!({})).unwrap();
    let sp = &spots(&s)[0];
    assert!((sp.points[0].x - 0.5).abs() < 1e-9 && sp.fill.is_some(), "undo restores the stroke with its fill");
}

/// Writes cosine bands across the hole: four periods over the (grown) hole's width, vertical in the
/// image it is given. Records the period it used.
/// (A phase, so the bands are not mirror symmetric about the hole's centre.)
const PHASE: f32 = 1.0;

struct Bands(std::sync::Mutex<f32>);

impl Inpaint for Bands {
    fn id(&self) -> &str {
        "bands"
    }

    fn inpaint(&self, rgb: &[[f32; 3]], known: &[bool], w: usize, _h: usize) -> Result<Vec<[f32; 3]>, Error> {
        let xs: Vec<usize> = known.iter().enumerate().filter(|(_, k)| !**k).map(|(i, _)| i % w).collect();
        let (lo, hi) = (xs.iter().min().copied().unwrap_or(0) as f32, xs.iter().max().copied().unwrap_or(0) as f32 + 1.0);
        let period = (hi - lo) / 4.0;
        *self.0.lock().unwrap() = period;
        let centre = (lo + hi) / 2.0;
        Ok(rgb
            .iter()
            .zip(known)
            .enumerate()
            .map(
                |(i, (p, k))| if *k { *p } else { [0.5 + 0.4 * (std::f32::consts::TAU * ((i % w) as f32 + 0.5 - centre) / period + PHASE).cos(); 3] },
            )
            .collect())
    }
}

/// Make a Bands fill on a photo edited by `edit`, render it, and return how well the rendered hole
/// correlates with the bands as the model drew them (found through the frames of the model's image
/// and of the render).
fn band_correlation(edit: impl FnOnce(&mut lightcraft_develop::DevelopSettings)) -> f64 {
    use lightcraft_geom::Point;
    use lightcraft_pipeline::geometry::Frame;
    let bands = Arc::new(Bands(std::sync::Mutex::new(0.0)));
    struct Shared(Arc<Bands>);
    impl Inpaint for Shared {
        fn id(&self) -> &str {
            self.0.id()
        }
        fn inpaint(&self, rgb: &[[f32; 3]], known: &[bool], w: usize, h: usize) -> Result<Vec<[f32; 3]>, Error> {
            self.0.inpaint(rgb, known, w, h)
        }
    }
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Shared(bands.clone())));
    let id = s.active().unwrap();
    let mut dd = (*s.develop_of(id).unwrap()).clone();
    edit(&mut dd);
    s.set_develop(id, dd, "Straighten").unwrap();
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03, "feather": 0})).unwrap();
    assert_eq!(r["fill"], "filled", "{r}");
    let period = f64::from(*bands.0.lock().unwrap());

    // where each rendered pixel lies on the model's image (the uncropped, unrotated stage)
    let dd = (*s.develop_of(id).unwrap()).clone();
    let src = s.source_now(id, crate::media::SourceLevel::Full).unwrap();
    let info = s.source_info(id);
    let stage = lightcraft_pipeline::spot_stage_image(&src, &info, &dd, 0, src.width.max(src.height)).unwrap();
    let (sw, sh) = (stage.img.width, stage.img.height);
    let to_stage = stage.frame.norm_to_out(sw, sh);
    let centre = to_stage.apply(Point::new(0.5, 0.5));

    let img = s.render_now(id, 800, 800).unwrap().image;
    let (rw, rh) = (img.width, img.height);
    let render_frame = Frame::new(src.width, src.height, &dd, true);
    let to_norm = render_frame.out_to_norm(rw, rh);
    let c_out = render_frame.norm_to_out(rw, rh).apply(Point::new(0.5, 0.5));
    let r_out = 0.03 * render_frame.px_per_long(rw);
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for y in 0..rh {
        for x in 0..rw {
            let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
            if (px - c_out.x).hypot(py - c_out.y) < 0.8 * r_out {
                let on_stage = to_stage.apply(to_norm.apply(Point::new(px, py)));
                want.push((std::f64::consts::TAU * (on_stage.x - centre.x) / period + f64::from(PHASE)).cos());
                let p = img.get(x, y);
                got.push((f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0);
            }
        }
    }
    assert!(got.len() > 500, "{} samples", got.len());
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (mg, mw) = (mean(&got), mean(&want));
    let cov: f64 = got.iter().zip(&want).map(|(g, w)| (g - mg) * (w - mw)).sum();
    let (vg, vw): (f64, f64) = (got.iter().map(|g| (g - mg).powi(2)).sum(), want.iter().map(|w| (w - mw).powi(2)).sum());
    cov / (vg * vw).sqrt()
}

#[test]
fn a_stored_fill_reproduces_the_model_under_a_straighten() {
    let r = band_correlation(|d| d.geometry.rotate = 5.0);
    assert!(r > 0.8, "the rendered hole follows the model's bands: r = {r:.3}");
}

#[test]
fn a_stored_fill_reproduces_the_model_on_a_mirrored_photo() {
    let r = band_correlation(|d| d.crop.flip_h = true);
    assert!(r > 0.8, "the rendered hole follows the model's bands: r = {r:.3}");
}

#[test]
fn pasted_sneaky_erase_spots_are_filled_for_their_new_photo() {
    let mut s = with_stripes();
    let a = s.active().unwrap();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let from_a = spots(&s)[0].fill.clone().unwrap();
    s.execute("develop.copy", &json!({"groups": ["spots"]})).unwrap();
    let b = s.catalog.photos().map(|p| p.id).find(|id| *id != a).unwrap();
    s.selection = crate::Selection::single(b);
    s.execute("develop.paste", &json!({})).unwrap();
    let sp = &s.develop_of(b).unwrap().spots;
    assert_eq!(sp.len(), 1);
    let on_b = sp[0].fill.clone().expect("the pasted spot is filled");
    assert_ne!(on_b, from_a, "B's fill comes from B's pixels");
}

#[test]
fn moving_a_sneaky_erase_spot_refills_it() {
    let mut s = with_stripes();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let old = spots(&s)[0].fill.clone().unwrap().rect;
    let inside = |r: [f64; 4]| r[0] <= 0.3 && r[1] <= 0.3 && r[2] >= 0.3 && r[3] >= 0.3;
    assert!(!inside(old));
    s.execute("spot.update", &json!({"index": 0, "move": [-0.2, -0.2]})).unwrap();
    assert!(inside(spots(&s)[0].fill.clone().unwrap().rect));
}
