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

/// Wait for the fill worker, then apply what it made. (Generous: the worker decodes the full-size
/// photo itself, which is slow on a machine busy with other test binaries.)
fn settle(s: &mut Session) -> crate::segment::Polled {
    let mut polled = crate::segment::Polled::default();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
    while std::time::Instant::now() < deadline {
        let p = s.fill_poll();
        polled.changed |= p.changed;
        polled.messages.extend(p.messages);
        if !s.filler.busy() {
            let p = s.fill_poll();
            polled.changed |= p.changed;
            polled.messages.extend(p.messages);
            return polled;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("the fill worker did not finish");
}

fn background() -> Session {
    let mut s = with_stripes();
    s.filler.background = true;
    s
}

#[test]
fn queued_fills_apply_on_poll() {
    let mut s = background();
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "queued", "{r}");
    assert!(spots(&s)[0].fill.is_none(), "the spot is pushed unfilled");
    let polled = settle(&mut s);
    assert!(polled.changed);
    assert!(polled.messages.is_empty(), "{:?}", polled.messages);
    assert_eq!(spots(&s)[0].fill.as_ref().map(|f| f.model.as_str()), Some("stripes"));
    // the fill is one more history step, and undoing it leaves the stroke
    s.execute("edit.undo", &json!({})).unwrap();
    assert_eq!(spots(&s).len(), 1);
    assert!(spots(&s)[0].fill.is_none());
}

#[test]
fn a_late_fill_for_a_deleted_spot_is_dropped() {
    let mut s = background();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    s.execute("spot.delete", &json!({"index": 0})).unwrap();
    s.execute("spot.add", &json!({"mode": "heal", "points": [[0.2, 0.2]], "size": 0.03})).unwrap();
    let before = s.develop_of(s.active().unwrap()).unwrap();
    let polled = settle(&mut s);
    assert!(!polled.changed);
    let after = s.develop_of(s.active().unwrap()).unwrap();
    assert!(std::sync::Arc::ptr_eq(&before, &after), "the poll wrote to the photo");
    assert!(spots(&s)[0].fill.is_none());
}

#[test]
fn a_fill_for_a_moved_spot_is_dropped_and_the_new_one_applies() {
    let mut s = background();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    s.execute("spot.update", &json!({"index": 0, "move": [-0.2, -0.2]})).unwrap();
    settle(&mut s);
    let r = spots(&s)[0].fill.clone().expect("the moved stroke is filled").rect;
    assert!(r[0] <= 0.3 && r[2] >= 0.3, "{r:?}");
}

#[test]
fn model_commands_without_the_model() {
    let dir = std::env::temp_dir().join(format!("lc-fill-engine-cmds-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = Session::with_demo();
    s.filler.dir = Some(dir.clone());
    let st = s.execute("fill.model.status", &json!({})).unwrap();
    assert_eq!(st["installed"], false, "{st}");
    assert_eq!(st["dir"], json!(dir.display().to_string()), "{st}");
    assert_eq!(st["download"]["running"], false, "{st}");
    assert!(st["sizeBytes"].as_u64().unwrap() > 0 && st["mirrors"].as_u64().unwrap() > 0, "{st}");
    let e = s.execute("fill.model.download", &json!({})).unwrap_err();
    let text = e.to_string();
    assert!(text.contains("MIT") && text.contains("https://"), "{text}");
    let c = s.execute("fill.model.cancel", &json!({})).unwrap();
    assert_eq!(c["cancelled"], false);
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let e = s.execute("spot.refill", &json!({"index": 0})).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::ModelMissing(AiModel::FillModel), "{e}");
}

#[test]
fn refill_makes_a_new_fill_in_one_step() {
    let mut s = with_stripes();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let r = s.execute("spot.refill", &json!({"index": 0})).unwrap();
    assert_eq!((r["index"].as_u64(), r["fill"].as_str()), (Some(0), Some("filled")), "{r}");
    assert!(spots(&s)[0].fill.is_some());
    s.execute("edit.undo", &json!({})).unwrap();
    assert!(spots(&s)[0].fill.is_some(), "one undo took back the refill only");
    s.execute("spot.add", &json!({"mode": "heal", "points": [[0.2, 0.2]], "size": 0.03})).unwrap();
    assert!(s.execute("spot.refill", &json!({"index": 1})).is_err(), "only Sneaky Erase spots are refilled");
}

#[test]
fn a_sync_from_a_photo_with_a_sneaky_erase_spot_reports_the_fills() {
    let mut s = with_stripes();
    let a = s.active().unwrap();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let b = s.catalog.photos().map(|p| p.id).find(|id| *id != a).unwrap();
    s.selection = crate::Selection { ids: vec![a, b], active: Some(a) };
    let r = s.execute("develop.sync", &json!({"groups": ["spots"]})).unwrap();
    assert!(s.develop_of(b).unwrap().spots[0].fill.is_some(), "the target's spot is filled");
    assert_eq!(r["fills"]["filled"], 1, "{r}");
}

#[test]
fn a_sync_without_the_model_says_so() {
    let dir = std::env::temp_dir().join(format!("lc-fill-engine-sync-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = with_stripes();
    let a = s.active().unwrap();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    s.filler = Filler::default();
    s.filler.dir = Some(dir);
    let b = s.catalog.photos().map(|p| p.id).find(|id| *id != a).unwrap();
    s.selection = crate::Selection { ids: vec![a, b], active: Some(a) };
    let r = s.execute("develop.sync", &json!({"groups": ["spots"]})).unwrap();
    assert_eq!(r["fills"]["modelMissing"], 1, "{r}");
    assert!(r["fills"]["message"].as_str().is_some_and(|m| !m.is_empty()), "{r}");
}

/// A model that fails with a message, and counts its calls.
struct Broken(std::sync::atomic::AtomicUsize);

impl Inpaint for Broken {
    fn id(&self) -> &str {
        "broken"
    }

    fn inpaint(&self, _: &[[f32; 3]], _: &[bool], _: usize, _: usize) -> Result<Vec<[f32; 3]>, Error> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(Error::Model("the weights are corrupt".into()))
    }
}

#[test]
fn a_model_error_reaches_the_command_result() {
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Broken(Default::default())));
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "failed", "{r}");
    assert!(r["message"].as_str().is_some_and(|m| m.contains("the weights are corrupt")), "{r}");
    assert!(spots(&s)[0].fill.is_none());
}

#[test]
fn a_model_error_in_the_background_reaches_the_poll() {
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Broken(Default::default())));
    s.filler.background = true;
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let polled = settle(&mut s);
    assert!(polled.messages.iter().any(|m| m.contains("the weights are corrupt")), "{:?}", polled.messages);
    assert!(spots(&s)[0].fill.is_none());
}

/// A fill whose data is `len` bytes (not a real grid: only its size counts against the budget).
fn padding(len: usize) -> lightcraft_develop::StoredFill {
    lightcraft_develop::StoredFill { model: "pad".into(), rect: [0.0, 0.0, 0.1, 0.1], w: 1, h: 1, data: "A".repeat(len), grid: None }
}

#[test]
fn a_photo_whose_fill_budget_is_spent_refuses_another_fill() {
    let budget = lightcraft_develop::MAX_STORED_FILL_BYTES;
    // spent exactly: refused before the model runs
    let mut s = Session::with_demo();
    let model = Arc::new(Broken(Default::default()));
    s.filler.set_model_for_tests(model.clone());
    let id = s.active().unwrap();
    let mut d = (*s.develop_of(id).unwrap()).clone();
    d.spots.push(lightcraft_develop::Spot {
        mode: lightcraft_develop::SpotMode::SneakyErase,
        points: vec![lightcraft_geom::Point::new(0.1, 0.1)],
        fill: Some(padding(budget)),
        ..Default::default()
    });
    s.set_develop(id, d, "seed").unwrap();
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "failed", "{r}");
    assert!(r["message"].as_str().is_some_and(|m| m.contains("too many Sneaky Erase areas")), "{r}");
    assert!(spots(&s)[1].fill.is_none());
    assert_eq!(model.0.load(std::sync::atomic::Ordering::SeqCst), 0, "the model ran for a fill that cannot be kept");

    // nearly spent: the new fill is made, found too big, and not stored
    let mut s = with_stripes();
    let id = s.active().unwrap();
    let mut d = (*s.develop_of(id).unwrap()).clone();
    d.spots.push(lightcraft_develop::Spot {
        mode: lightcraft_develop::SpotMode::SneakyErase,
        points: vec![lightcraft_geom::Point::new(0.1, 0.1)],
        fill: Some(padding(budget - 4)),
        ..Default::default()
    });
    s.set_develop(id, d, "seed").unwrap();
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "failed", "{r}");
    assert!(r["message"].as_str().is_some_and(|m| m.contains("too many Sneaky Erase areas")), "{r}");
    assert!(spots(&s)[1].fill.is_none());
}

#[test]
fn setting_the_mode_it_already_has_keeps_the_fill() {
    let mut s = with_stripes();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let fill = spots(&s)[0].fill.clone().unwrap();
    // a model that would make a different fill, if it were asked
    s.filler.set_model_for_tests(Arc::new(Broken(Default::default())));
    let r = s.execute("spot.update", &json!({"index": 0, "mode": "sneakyErase", "opacity": 80})).unwrap();
    assert!(r.get("fill").is_none(), "{r}");
    assert_eq!(spots(&s)[0].fill, Some(fill));
}

/// A model that panics.
struct Panics;

impl Inpaint for Panics {
    fn id(&self) -> &str {
        "panics"
    }

    fn inpaint(&self, _: &[[f32; 3]], _: &[bool], _: usize, _: usize) -> Result<Vec<[f32; 3]>, Error> {
        panic!("the model blew up");
    }
}

/// A model that waits at a gate before it answers, and counts its calls.
struct Gated {
    open: Arc<std::sync::atomic::AtomicBool>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl Inpaint for Gated {
    fn id(&self) -> &str {
        "gated"
    }

    fn inpaint(&self, rgb: &[[f32; 3]], known: &[bool], w: usize, h: usize) -> Result<Vec<[f32; 3]>, Error> {
        use std::sync::atomic::Ordering::SeqCst;
        self.calls.fetch_add(1, SeqCst);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !self.open.load(SeqCst) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        Stripes.inpaint(rgb, known, w, h)
    }
}

fn fill_tasks(s: &Session) -> Vec<crate::activity::TaskInfo> {
    s.activity.list().into_iter().filter(|t| t.kind == "fill").collect()
}

#[test]
fn a_panicking_model_is_a_message_and_the_worker_carries_on() {
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Panics));
    s.filler.background = true;
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let polled = settle(&mut s);
    assert!(!polled.messages.is_empty(), "the panic is reported");
    assert!(spots(&s)[0].fill.is_none());
    assert!(fill_tasks(&s).is_empty());
    // the same worker makes the next fill
    s.filler.set_model_for_tests(Arc::new(Stripes));
    let r = s.execute("spot.refill", &json!({"index": 0})).unwrap();
    assert_eq!(r["fill"], "queued", "{r}");
    settle(&mut s);
    assert!(spots(&s)[0].fill.is_some(), "the worker died with the panic");
}

#[test]
fn cancelling_the_queue_drops_its_fills_and_clears_the_task() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    let (open, calls) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Gated { open: open.clone(), calls: calls.clone() }));
    s.filler.background = true;
    for x in [0.2, 0.4, 0.6, 0.8] {
        s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[x, 0.5]], "size": 0.03})).unwrap();
    }
    s.fill_poll();
    let tasks = fill_tasks(&s);
    assert_eq!(tasks.len(), 1, "one entry for the whole queue");
    assert!(tasks[0].cancellable);
    s.activity.cancel(tasks[0].id).unwrap();
    s.fill_poll(); // drops the queue (the job at the gate, if started, is dropped too)
    open.store(true, SeqCst);
    let polled = settle(&mut s);
    assert!(!polled.changed, "a cancelled queue applied a fill");
    assert!(spots(&s).iter().all(|sp| sp.fill.is_none()));
    assert_eq!(s.filler.queued(), 0);
    assert!(fill_tasks(&s).is_empty(), "the task is cleared");
    assert!(calls.load(SeqCst) < 4, "the queued jobs ran anyway");
}

#[test]
fn a_burst_of_updates_to_one_stroke_runs_the_model_for_the_newest_only() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    let (open, calls) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Gated { open: open.clone(), calls: calls.clone() }));
    s.filler.background = true;
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.3, 0.5]], "size": 0.03})).unwrap();
    // a drag: one update per frame, each queueing a fill
    let n = 12;
    for _ in 0..n {
        s.execute("spot.update", &json!({"index": 0, "move": [0.02, 0.0]})).unwrap();
    }
    open.store(true, SeqCst);
    settle(&mut s);
    let ran = calls.load(SeqCst);
    assert!(ran <= 2, "the model ran {ran} times for {} queued fills of one stroke", n + 1);
    let sp = &spots(&s)[0];
    let r = sp.fill.as_ref().expect("the stroke is filled where it ended").rect;
    let p = sp.points[0];
    assert!(r[0] <= p.x && p.x <= r[2] && r[1] <= p.y && p.y <= r[3], "{r:?} misses the stroke at {p:?}");
}

#[test]
fn a_background_fill_decodes_the_photo_on_the_worker() {
    use crate::media::SourceLevel;
    let mut s = background();
    let id = s.active().unwrap();
    assert!(!s.media.has_source(id, SourceLevel::Full), "the test needs a photo not decoded yet");
    let r = s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "queued", "{r}");
    assert!(!s.media.has_source(id, SourceLevel::Full), "the full-size photo was decoded on the calling thread");
    settle(&mut s);
    assert!(spots(&s)[0].fill.is_some(), "the worker made the fill");
}

#[test]
fn a_paste_or_sync_that_carries_no_spots_makes_no_fills() {
    let mut s = Session::with_demo();
    let model = Arc::new(Broken(Default::default()));
    s.filler.set_model_for_tests(model.clone());
    let a = s.active().unwrap();
    let b = s.catalog.photos().map(|p| p.id).find(|id| *id != a).unwrap();
    // B has a stroke of its own that is still waiting for its fill
    let mut d = (*s.develop_of(b).unwrap()).clone();
    d.spots.push(lightcraft_develop::Spot {
        mode: lightcraft_develop::SpotMode::SneakyErase,
        points: vec![lightcraft_geom::Point::new(0.5, 0.5)],
        size: 0.03,
        ..Default::default()
    });
    s.set_develop(b, d, "seed").unwrap();
    s.selection = crate::Selection { ids: vec![a, b], active: Some(a) };
    let r = s.execute("develop.sync", &json!({"groups": ["light"]})).unwrap();
    assert!(r.get("fills").is_none(), "{r}");
    s.execute("develop.copy", &json!({"groups": ["light"]})).unwrap();
    s.selection = crate::Selection::single(b);
    let r = s.execute("develop.paste", &json!({})).unwrap();
    assert!(r.get("fills").is_none(), "{r}");
    assert_eq!(model.0.load(std::sync::atomic::Ordering::SeqCst), 0, "a command that wrote no spots ran the model");
}

/// A model that gives back the image it was given (the hole keeps what was there).
struct Echo;

impl Inpaint for Echo {
    fn id(&self) -> &str {
        "echo"
    }

    fn inpaint(&self, rgb: &[[f32; 3]], _: &[bool], _: usize, _: usize) -> Result<Vec<[f32; 3]>, Error> {
        Ok(rgb.to_vec())
    }
}

/// The stored log ratios (stops) of an Echo fill over a stroke on a scene that is `level` everywhere.
fn uniform_scene_stops(level: f32) -> Vec<[f32; 3]> {
    use lightcraft_pipeline::{SpotStage, geometry::Frame};
    let (w, h) = (240, 160);
    let frame = Frame::new(w, h, &lightcraft_develop::DevelopSettings::default(), false);
    let stage = SpotStage { img: lightcraft_raster::Rgb32f::filled(w, h, [level; 3]), ppl: frame.px_per_long(w), frame };
    let spot = lightcraft_develop::Spot {
        mode: lightcraft_develop::SpotMode::SneakyErase,
        points: vec![lightcraft_geom::Point::new(0.5, 0.5)],
        size: 0.05,
        ..Default::default()
    };
    crate::fill::make_fill(&Echo, &stage, &spot, 1.0).unwrap().log_ratio().unwrap()
}

#[test]
fn a_fill_on_bright_surroundings_is_as_bright_as_its_ring() {
    for level in [1.5, 0.2] {
        let worst = uniform_scene_stops(level).iter().flatten().fold(0.0f32, |m, v| m.max(v.abs()));
        // (within a few percent: 2^0.05 ≈ 1.035)
        assert!(worst < 0.05, "on a scene at {level} the fill is {worst} stops off its surroundings");
    }
}

#[test]
fn a_queued_fill_finds_its_stroke_after_an_earlier_one_is_deleted() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    let (open, calls) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let mut s = Session::with_demo();
    s.filler.set_model_for_tests(Arc::new(Gated { open: open.clone(), calls }));
    s.filler.background = true;
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.3, 0.5]], "size": 0.03})).unwrap();
    s.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.7, 0.5]], "size": 0.03})).unwrap();
    s.execute("spot.delete", &json!({"index": 0})).unwrap();
    open.store(true, SeqCst);
    settle(&mut s);
    let left = spots(&s);
    assert_eq!(left.len(), 1);
    assert!((left[0].points[0].x - 0.7).abs() < 1e-9);
    assert!(left[0].fill.is_some(), "the second stroke lost its fill when the first was deleted");
}
