//! Learned fill for the Remove tool's Sneaky Erase mode: MI-GAN (Picsart AI Research, 2023)
//! inpainting in pure Rust on candle.
//!
//! The network is described in [`migan`]; its weights are read straight out of the published
//! `migan.onnx` file by a small protobuf reader ([`onnx`]), so no ONNX runtime is involved. The
//! weights are not part of LightCraft: [`fetch`] downloads them only when the user asks for it.
//!
//! [`Inpaint`] is what the engine sees, and is compiled on every target; the model itself runs
//! natively only (Metal on macOS, else the CPU). No UI dependencies (L3).
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

#[cfg(not(target_arch = "wasm32"))]
pub mod fetch;
#[cfg(not(target_arch = "wasm32"))]
pub mod migan;
#[cfg(not(target_arch = "wasm32"))]
pub mod onnx;

use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use candle_core::Device;

/// The id a stored fill records for MI-GAN's 512 × 512 model, so a later version of the
/// model (or another model) can tell the fills apart.
pub const MODEL_ID: &str = "migan-512@1";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("fill model: {0}")]
    Model(String),
    #[error("fill model file not found: {0}")]
    Missing(PathBuf),
    #[cfg(not(target_arch = "wasm32"))]
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

/// A model that fills holes in an image.
pub trait Inpaint: Send + Sync {
    /// The model's id, as stored with a fill ([`MODEL_ID`] for MI-GAN).
    fn id(&self) -> &str;

    /// Fill the pixels of `rgb` (`w`×`h`, row-major, display-encoded 0..1) where `known` is
    /// false. Returns `w*h` pixels; every `known` pixel is returned unchanged.
    fn inpaint(&self, rgb: &[[f32; 3]], known: &[bool], w: usize, h: usize) -> Result<Vec<[f32; 3]>, Error>;
}

#[cfg(not(target_arch = "wasm32"))]
/// The best device here: Metal on macOS (when a GPU is available), else the CPU.
pub fn best_device() -> Device {
    #[cfg(target_os = "macos")]
    if let Ok(d) = Device::new_metal(0) {
        return d;
    }
    Device::Cpu
}
