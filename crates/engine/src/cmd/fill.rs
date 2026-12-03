//! Sneaky Erase's model: its status, download and cancel (mirroring `segment.model.*`), and
//! `spot.refill`.

use serde_json::{Value, json};

use super::{CommandSpec, bad, cmd, has_active, masks::spot_index};
use crate::EngineError;
use crate::fill::{Filler, LICENSE_NAME, LICENSE_URL, MODEL_BYTES};

pub(super) fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            query "fill.model.status",
            "Sneaky Erase Model Status",
            [],
            None,
            "{} — whether this build has Sneaky Erase, whether its model (MI-GAN, about 30 MB, MIT licence) is installed (and where), busy, and the download's progress → {available, installed, dir, sizeBytes, license, licenseUrl, mirrors, busy, download: {running, done, total, file, error, cancelled, finished}}",
            super::always,
            |s, _| {
                let f = &s.filler;
                Ok(json!({
                    "available": Filler::AVAILABLE,
                    "installed": f.installed(),
                    "dir": f.dir.as_ref().map(|d| d.display().to_string()),
                    "sizeBytes": MODEL_BYTES,
                    "license": LICENSE_NAME,
                    "licenseUrl": LICENSE_URL,
                    "mirrors": f.mirrors().len(),
                    "busy": f.busy(),
                    "download": f.download_status(),
                }))
            }
        ),
        cmd!(
            query "fill.model.download",
            "Download Sneaky Erase Model",
            [],
            None,
            "{acknowledged: true} — download the Sneaky Erase model (about 30 MB, Picsart AI Research's MIT licence, not LightCraft's) in the background, from the configured mirrors; only after the user agreed to it. Watch fill.model.status; fill.model.cancel stops it (it resumes later) → {started, installed, downloading}",
            super::always,
            |s, p| {
                let c = "fill.model.download";
                if p.get("acknowledged").and_then(Value::as_bool) != Some(true) {
                    return Err(bad(
                        c,
                        format!(
                            "the Sneaky Erase model is a {:.0} MB download under the {LICENSE_NAME} licence ({LICENSE_URL}): pass `acknowledged: true` once the user has agreed to download it",
                            MODEL_BYTES as f64 / 1e6
                        ),
                    ));
                }
                let started = s.filler.start_download(&s.activity).map_err(EngineError::Other)?;
                Ok(json!({"started": started, "installed": s.filler.installed(), "downloading": s.filler.download_status().running}))
            }
        ),
        cmd!(
            query "fill.model.cancel",
            "Cancel Sneaky Erase Model Download",
            [],
            None,
            "{} — stop the Sneaky Erase download (what has arrived is kept, and a new download resumes from it) → {cancelled}",
            super::always,
            |s, _| Ok(json!({"cancelled": s.filler.cancel_download()}))
        ),
        cmd!(
            "spot.refill",
            "Refill Spot",
            [],
            None,
            "{index? (the selected spot)} — make the model's fill for a Sneaky Erase spot again (one undo step) → {index, fill: filled|queued|modelMissing|failed, message?}; without the model it fails with kind ModelMissing",
            has_active,
            |s, p| {
                let c = "spot.refill";
                let i = spot_index(s, p, c)?;
                let id = s.active().ok_or_else(|| bad(c, "no active photo"))?;
                let mut d = (*s.develop_of(id).unwrap_or_default()).clone();
                if d.spots[i].mode != lightcraft_develop::SpotMode::SneakyErase {
                    return Err(bad(c, "only Sneaky Erase spots have a fill to make again"));
                }
                s.filler.require_model()?;
                // the old fill goes and the new one comes in one history step (in the background: the
                // fill is a step of its own when it arrives, as for a new stroke)
                d.spots[i].fill = None;
                let (outcome, fill) = s.compute_fill(id, &d, i);
                d.spots[i].fill = fill;
                s.set_develop(id, d, "Sneaky Erase")?;
                let mut out = json!({"index": i});
                if let (Some(o), Value::Object(f)) = (out.as_object_mut(), outcome.to_json(s)) {
                    o.extend(f);
                }
                Ok(out)
            }
        ),
    ]
}
