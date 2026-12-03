use super::{LightcraftApp, Tokens};

/// No Sneaky Erase model, no download running and nowhere to download it from: installing it by
/// hand is all the dialog can offer.
pub(super) fn fill_by_hand(fill: &lightcraft_engine::fill::Filler) -> bool {
    !fill.installed() && !fill.download_status().running && fill.mirrors().is_empty()
}

/// The guide to Sneaky Erase and its model.
const FILL_HELP: &str = "https://github.com/storytold/lightcraft/blob/main/docs/sneaky-erase.md#the-model";

/// The Sneaky Erase dialog: what the model is, its size, folder and licence, and the download's progress.
pub(super) fn fill_model_body(app: &mut LightcraftApp, ui: &mut egui::Ui, error: Option<&str>) {
    use lightcraft_engine::fill::{LICENSE_NAME, LICENSE_URL, MODEL_BYTES};
    let t = Tokens::get(ui.ctx());
    let fill = &app.session.filler;
    let d = fill.download_status();
    if fill.installed() {
        ui.label(crate::i18n::tr("The Sneaky Erase model is installed. Draw over what to remove with Sneaky Erase."));
        return;
    }
    let mb = |b: u64| b as f64 / 1e6;
    ui.label(crate::i18n::tr(
        "Sneaky Erase fills what you paint over with a small learned model (MI-GAN). It isn't part of LightCraft, and everything else works without it: until it is installed the spot shows Content-Aware fill.",
    ));
    let dir = fill.dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
    ui.label(format!("{} {:.0} MB, {} {dir}", crate::i18n::tr("A one-time download of about"), mb(MODEL_BYTES), crate::i18n::tr("saved in")));
    ui.label(
        egui::RichText::new(format!(
            "{} {LICENSE_NAME} — {}",
            crate::i18n::tr("Licence:"),
            crate::i18n::tr("Picsart AI Research's terms, not LightCraft's. Downloading it means accepting them.")
        ))
        .color(t.text_label),
    );
    let r = ui.link(crate::i18n::tr("Read the model licence")).on_hover_text(LICENSE_URL);
    crate::widgets::register(ui, "link:fillLicense", r.rect);
    if r.clicked() {
        let _ = crate::links::open(app, LICENSE_URL);
    }
    let fill = &app.session.filler;
    if d.running {
        ui.add_space(4.0);
        let text = format!("{:.1} / {:.1} MB · {}", mb(d.done), mb(d.total), d.file);
        crate::progress::Progress::new(crate::progress::fraction_of(d.done, d.total)).label(text).widget("progress:fillDownload").show(ui);
        let r = ui.button(crate::i18n::tr("Cancel Download"));
        crate::widgets::register(ui, "button:fillCancel", r.rect);
        if r.clicked() {
            app.session.filler.cancel_download();
        }
        ui.label(egui::RichText::new(crate::i18n::tr("You can close this: the download continues, and resumes if interrupted.")).color(t.text_dim));
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
        return;
    }
    if fill.mirrors().is_empty() {
        // nothing to download from: say how to install it by hand, with the guide a click away
        ui.label(
            egui::RichText::new(crate::i18n::tr(
                "This build can't download the model yet. To install it by hand, put migan.onnx (the Picsart AI Research MI-GAN weights) in the folder above: Sneaky Erase works as soon as it is there.",
            ))
            .color(t.text_dim),
        );
        let r = ui.link(crate::i18n::tr("How to install the model")).on_hover_text(FILL_HELP);
        crate::widgets::register(ui, "link:fillHelp", r.rect);
        if r.clicked()
            && let Err(e) = crate::links::open(app, FILL_HELP)
        {
            app.toast(ui.ctx(), e);
        }
    }
    if let Some(e) = error.map(str::to_string).or(d.error) {
        ui.label(egui::RichText::new(format!("{} {e}", crate::i18n::tr("The download didn't work:"))).color(egui::Color32::from_rgb(230, 90, 80)));
    }
}
