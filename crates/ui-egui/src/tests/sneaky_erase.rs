//! Sneaky Erase in the Remove panel: a stroke without the model installed offers the download
//! (the spot stays, rendering as Content-Aware fill) instead of failing silently.

use std::time::Duration;

use serde_json::json;

use crate::headless::Headless;
use crate::state::Dialog;
use crate::{LightcraftApp, Services};

const T: Duration = Duration::from_secs(20);

#[test]
fn a_missing_model_offers_the_download() {
    let dir = std::env::temp_dir().join(format!("lc-sneaky-empty-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    app.session.filler.dir = Some(dir.clone());
    let mut h = Headless::new(app, [1200.0, 800.0], 1.0);
    for (method, params) in [("ui.set", json!({"view": "detail"})), ("engine.execute", json!({"command": "panel.remove"}))] {
        let r = h.request(method, params, T);
        assert_eq!(r["ok"], true, "{r}");
    }
    h.app.ui.tool = "sneakyErase".into();
    h.step();
    let id = h.app.session.active().expect("active photo");
    assert!(h.app.ui.dialog.is_none());
    let r = h.request(
        "ui.pointer",
        json!({"events": [{"kind": "down", "x": 0.4, "y": 0.4}, {"kind": "drag", "x": 0.45, "y": 0.42}, {"kind": "up", "x": 0.45, "y": 0.42}]}),
        T,
    );
    assert_eq!(r["ok"], true, "{r}");
    h.step();
    let spots = h.app.session.develop_of(id).unwrap_or_default().spots.clone();
    assert_eq!(spots.len(), 1, "the stroke stays as a spot");
    assert_eq!(spots[0].mode, lightcraft_develop::SpotMode::SneakyErase);
    assert!(spots[0].fill.is_none());
    assert!(matches!(h.app.ui.dialog, Some(Dialog::FillModel { .. })), "{:?}", h.app.ui.dialog);
    let _ = std::fs::remove_dir_all(dir);
}

/// A sync that brings Sneaky Erase spots to a photo while the model is missing offers the download,
/// as a stroke does.
#[test]
fn a_sync_without_the_model_offers_the_download() {
    let dir = std::env::temp_dir().join(format!("lc-sneaky-sync-empty-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    app.session.filler.dir = Some(dir.clone());
    let a = app.session.active().expect("active photo");
    let b = app.session.catalog.photos().map(|p| p.id).find(|id| *id != a).expect("a second photo");
    // the stroke was made earlier, straight on the session (no dialog yet)
    app.session.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    app.session.execute("library.select", &json!({"ids": [a.0, b.0], "active": a.0})).unwrap();
    let mut h = Headless::new(app, [1200.0, 800.0], 1.0);
    h.step();
    assert!(h.app.ui.dialog.is_none());
    let r = h.request("engine.execute", json!({"command": "develop.sync", "params": {"groups": ["spots"]}}), T);
    assert_eq!(r["ok"], true, "{r}");
    h.step();
    assert!(matches!(h.app.ui.dialog, Some(Dialog::FillModel { .. })), "{:?}", h.app.ui.dialog);
    let _ = std::fs::remove_dir_all(dir);
}

/// Try Again (making the fill again) is offered for a Sneaky Erase spot without a usable fill only:
/// the model makes the same fill again from the same pixels.
#[test]
fn try_again_is_offered_for_an_unfilled_spot_only() {
    let mut app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    app.session.filler.dir = Some(std::env::temp_dir().join(format!("lc-sneaky-retry-{}", std::process::id())));
    let mut h = Headless::new(app, [1200.0, 800.0], 1.0);
    for (method, params) in [("ui.set", json!({"view": "detail"})), ("engine.execute", json!({"command": "panel.remove"}))] {
        let r = h.request(method, params, T);
        assert_eq!(r["ok"], true, "{r}");
    }
    let id = h.app.session.active().expect("active photo");
    h.app.session.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    let mut with_fill = |h: &mut Headless, fill: Option<lightcraft_develop::StoredFill>| {
        let mut d = (*h.app.session.develop_of(id).unwrap()).clone();
        d.spots[0].fill = fill;
        h.app.session.set_develop(id, d, "test").unwrap();
        h.step();
        h.step();
        h.app.widgets.iter().any(|(w, _)| w == "button:spotRefill")
    };
    let good = lightcraft_develop::StoredFill::from_log_ratio("test", [0.45, 0.45, 0.55, 0.55], 2, 2, &[[0.0; 3]; 4]);
    assert!(with_fill(&mut h, None), "an unfilled spot offers Try Again");
    assert!(!with_fill(&mut h, Some(good.clone())), "a filled spot offers Try Again");
    let damaged = lightcraft_develop::StoredFill { data: "!!".into(), ..good };
    assert!(with_fill(&mut h, Some(damaged)), "a spot whose fill does not decode offers Try Again");
}

/// When the model's download ends with it installed, the strokes made without it are filled.
#[test]
fn installing_the_model_fills_the_strokes_made_without_it() {
    let dir = std::env::temp_dir().join(format!("lc-sneaky-install-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    app.session.filler.dir = Some(dir.clone());
    let r = app.session.execute("spot.add", &json!({"mode": "sneakyErase", "points": [[0.5, 0.5]], "size": 0.03})).unwrap();
    assert_eq!(r["fill"], "modelMissing", "{r}");
    let mut h = Headless::new(app, [1200.0, 800.0], 1.0);
    h.step();
    // a download started here has ended with the weights in place (a stand-in file: the worker
    // finds it is not a model and says so, which shows the stroke was taken up)
    std::fs::write(dir.join("migan.onnx"), b"not a model").unwrap();
    h.app.ui.fill_downloading = true;
    h.step();
    for _ in 0..500 {
        h.step();
        if !h.app.session.filler.busy() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    h.step();
    let toast = h.app.ui.toast.as_ref().map(|t| t.0.clone()).unwrap_or_default();
    assert!(toast.contains("Sneaky Erase model:"), "the stroke made without the model was not filled: {toast:?}");
    let _ = std::fs::remove_dir_all(dir);
}

/// After Not Now the download is not offered again on each stroke (the toast still says why the
/// stroke shows Content-Aware fill).
#[test]
fn not_now_stops_the_offer_for_later_strokes() {
    let dir = std::env::temp_dir().join(format!("lc-sneaky-not-now-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut app = LightcraftApp::new(lightcraft_engine::Session::with_demo(), Services { png: None, ..Default::default() });
    app.session.filler.dir = Some(dir.clone());
    let mut h = Headless::new(app, [1200.0, 800.0], 1.0);
    for (method, params) in [("ui.set", json!({"view": "detail"})), ("engine.execute", json!({"command": "panel.remove"}))] {
        let r = h.request(method, params, T);
        assert_eq!(r["ok"], true, "{r}");
    }
    h.app.ui.tool = "sneakyErase".into();
    h.step();
    let stroke = |h: &mut Headless, x: f64| {
        let r = h.request("ui.pointer", json!({"events": [{"kind": "down", "x": x, "y": 0.4}, {"kind": "up", "x": x, "y": 0.4}]}), T);
        assert_eq!(r["ok"], true, "{r}");
        h.step();
    };
    stroke(&mut h, 0.4);
    assert!(matches!(h.app.ui.dialog, Some(Dialog::FillModel { .. })), "{:?}", h.app.ui.dialog);
    let r = h.request("ui.clickWidget", json!({"id": "button:dialogCancel"}), T);
    assert_eq!(r["ok"], true, "{r}");
    h.step();
    assert!(h.app.ui.dialog.is_none(), "{:?}", h.app.ui.dialog);
    h.app.ui.toast = None;
    stroke(&mut h, 0.6);
    let id = h.app.session.active().expect("active photo");
    assert_eq!(h.app.session.develop_of(id).unwrap_or_default().spots.len(), 2, "the second stroke is a spot");
    assert!(h.app.ui.dialog.is_none(), "the download was offered again: {:?}", h.app.ui.dialog);
    assert!(h.app.ui.toast.is_some(), "the second stroke says the model is missing");
    let _ = std::fs::remove_dir_all(dir);
}
