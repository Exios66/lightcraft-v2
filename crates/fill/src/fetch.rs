//! Downloading the MI-GAN model, only when the user asked for it. The downloader itself (mirrors,
//! resuming, checks, the pure-Rust HTTPS client) is the `lightcraft-fetch` crate; this module
//! says what MI-GAN needs and where it may come from.
//!
//! The weights are not part of LightCraft; they are Picsart AI Research's published ONNX file,
//! under the MIT License ([`LICENSE_URL`]), pinned by size and SHA-256.

pub use lightcraft_fetch::*;

use std::path::Path;

/// The one file [`crate::migan::MiGan::load`] reads.
pub const WEIGHTS_FILE: &str = "migan.onnx";

/// Size of the pinned `migan.onnx` (29.5 MB).
pub const MODEL_BYTES: u64 = 29_546_882;

/// The files the model needs, pinned to the published revision (Hugging Face LFS SHA-256).
pub const FILES: &[FileSpec] = &[FileSpec {
    name: WEIGHTS_FILE,
    size: Some(MODEL_BYTES),
    sha256: Some("593eba0b7e04730f1b61c0a3cbca68d97d8d6a7ff5c6a44a7b9d7fcd880fc5ae"),
    max: MODEL_BYTES,
}];

/// Where LightCraft downloads the model from, in order: each is a base URL, and file `f` is at
/// `<base>/<f>`. The default is the authors' Hugging Face repository at a pinned revision.
pub const DEFAULT_MIRRORS: &[&str] = &["https://huggingface.co/andraniksargsyan/migan/resolve/406830d0fa60666da0071c342ad2fbc8f30c5c64"];

/// Environment variable with extra mirrors (base URLs separated by commas, spaces or newlines),
/// tried before the defaults.
pub const MIRRORS_ENV: &str = "LIGHTCRAFT_FILL_MIRRORS";

/// The licence shown before the download.
pub const LICENSE_NAME: &str = "MIT (Picsart AI Research)";
/// Where the weights' licence can be read.
pub const LICENSE_URL: &str = "https://github.com/Picsart-AI-Research/MI-GAN/blob/main/LICENSE-WEIGHTS";

/// The mirrors to try for MI-GAN, in order: the environment variable's, then the mirrors file's
/// (one base URL per line, `#` comments), then [`DEFAULT_MIRRORS`].
pub fn mirrors(env: Option<&str>, file: Option<&Path>) -> Vec<String> {
    lightcraft_fetch::mirrors(env, file, DEFAULT_MIRRORS)
}

/// Whether `dir` holds the model file (present; [`crate::migan::MiGan::load`] checks its contents).
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join(WEIGHTS_FILE).is_file()
}
