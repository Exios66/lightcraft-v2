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
