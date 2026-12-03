# Sneaky Erase (brush, MI-GAN) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Remove-tool stroke in the new *Sneaky Erase* mode is filled by the MI-GAN model, the result is stored with the spot, and every render (preview, export, CLI, web, a machine without the model) draws it from the stored data.

**Architecture:** A new L3 crate `lightcraft-fill` reads MI-GAN's weights out of the published ONNX file and runs the network on candle. The engine renders the image as the spot stage sees it, runs the model on a context crop, and stores the result as a **per-channel log₂ ratio over a membrane fill** (`StoredFill`, shaped like `SegMask`). The pipeline re-solves the membrane from the current pixels at render time and multiplies the stored ratio back in. White-balance gains cancel in a ratio, so a stored fill re-tints with the photo.

**Tech Stack:** Rust 2024, candle 0.9.2 (`=0.9.2`, already pinned), miniz_oxide, lightcraft-fetch, egui (UI only).

**Spec:** `docs/superpowers/specs/2026-12-03-ai-remove-design.md`

**Scope of this plan (plan 1 of the spec's build order):** spec steps 1–2 plus the copy/sync decision and the UI for the brush path. **Not here:** the quality benchmark and detail recovery for spots larger than 1024 px (plan 2), object click / phrase / burst batch (plan 3), LaMa (blocked on its licence). There is no model chooser yet, because MI-GAN is the only model.

**Departure from the spec:** the spec has a stored fill record its photo's id and an input digest. This plan reaches the same end, never showing another photo's pixels, more simply: fills are stripped whenever settings leave their photo (`extract_groups`, Task 6) and recomputed on arrival. The spec's "residual over a membrane fill" is stored as a log₂ ratio, which white-balance gains cancel out of exactly.

## Global Constraints

- Branch: commit on `jjb`; push with `git push origin jjb:jjb-staging`. Never push to `main`; it is only pulled in.
- Feature name in UI text: **Sneaky Erase**. Wire value: `"sneakyErase"`. Enum: `SpotMode::SneakyErase`.
- Pure Rust; no ONNX runtime, Python or C++ in the product. candle `=0.9.2`, `default-features = false`.
- Every new crate root carries `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]`; `[lints] workspace = true`.
- Layers: `fill` is L3 (`xtask/src/layers.rs` TABLE); it may depend on L0–L2 crates only, not on `segment`.
- Weights: `migan.onnx`, 29,546,882 bytes, SHA-256 `593eba0b7e04730f1b61c0a3cbca68d97d8d6a7ff5c6a44a7b9d7fcd880fc5ae`, default mirror `https://huggingface.co/andraniksargsyan/migan/resolve/406830d0fa60666da0071c342ad2fbc8f30c5c64`. Licence shown before download: "MIT (Picsart AI Research)", `https://github.com/Picsart-AI-Research/MI-GAN/blob/main/LICENSE-WEIGHTS`. Never download without `acknowledged: true`.
- Never use the FFHQ variant. Never read `torch_utils/ops/*` in the MI-GAN repo (NVIDIA licence) or any GPL-family source.
- Stored fill limits: patch side ≤ `MAX_FILL_SIDE = 1024`; a photo's stored-fill data ≤ `MAX_STORED_FILL_BYTES = 32 MiB`.
- A missing or failed model is never silent: the spot renders with the classical content-aware fill, and the command result and the GUI say so (rule 15).
- UI strings go through `crate::i18n::tr` / `tr_format!` with English keys only; no locale files.
- Tests assert relations, not chosen constants (rule 28). Tests that need the weights call `lightcraft_testkit::skip!(Model, "...")` when `LIGHTCRAFT_FILL_DIR` is unset.
- Run `cargo xtask ci --quick` before each commit; report what didn't run.

## Review Focus

1. **A spot moved or resized after filling.** The stored fill no longer matches the hole, so it must be cleared and re-filled, never drawn offset. Test: Task 6 `moving_a_sneaky_erase_spot_refills_it`.
2. **Crop / straighten after filling.** The fill is stored in the same normalized frame as `points`, so it must stay over the hole when the crop or angle changes. Test: Task 3 `stored_fill_follows_the_hole_through_a_straighten`.
3. **Undo, or the spot deleted, while a fill is still running.** A late result must be dropped, not written into whatever spot now sits at that index. Test: Task 7 `a_late_fill_for_a_deleted_spot_is_dropped`.
4. **A damaged or unexpected model file** (truncated, wrong graph). The load returns an error, never a panic; the spot keeps the classical fill and the error is reported. Test: Task 4 `garbage_and_truncated_models_fail_to_load`.
5. **A spot at a corner of a photo smaller than the context crop.** The crop clamps to the image and the fill still covers the hole. Test: Task 6 `a_corner_spot_on_a_small_photo_fills_its_hole`.

---

### Task 1: Stored fill data model

**Files:**
- Create: `crates/develop/src/stored_fill.rs`
- Modify: `crates/develop/src/settings.rs:1241-1270` (`SpotMode`, `Spot`), `crates/develop/src/settings.rs:1171-1235` (visitors), `crates/develop/src/segmask.rs:73-127` (interner access), `crates/develop/src/lib.rs` (re-export, `from_untrusted_json` cap)
- Modify (add `..Default::default()` where a `Spot { .. }` literal breaks): `crates/engine/src/cmd/masks.rs:836,893,927`, `crates/pipeline/src/spots.rs:470,492,540,601`, `crates/ui-egui/src/tests/preview_limit.rs:488`, `crates/engine/src/media/tests.rs:488`, `crates/pipeline/src/tests_window.rs:349`, `crates/gpu/tests/it/equivalence.rs:1480`; `crates/ui-egui/src/panels/right/crop.rs:316-321` (exhaustive `match`; add `SpotMode::SneakyErase => "Sneaky Erase"`)
- Test: `crates/develop/src/stored_fill.rs` (`mod tests`), `crates/develop/src/lib.rs` (tests module)

**Interfaces:**
- Produces:
  - `pub const MAX_FILL_SIDE: usize = 1024;` `pub const MAX_STORED_FILL_BYTES: usize = 32 << 20;` `pub const MAX_STOPS: f32 = 8.0;`
  - `#[derive(Clone, Debug, PartialEq, Deserialize)] pub struct StoredFill { pub model: String, pub rect: [f64; 4], pub w: u32, pub h: u32, #[serde(default)] pub data: String, #[serde(default, skip_serializing_if = "Option::is_none")] pub grid: Option<u32> }`. `rect` is normalized `[x0, y0, x1, y1]` in the same frame as `Spot::points`.
  - `StoredFill::from_log_ratio(model: &str, rect: [f64; 4], w: usize, h: usize, stops: &[[f32; 3]]) -> StoredFill`: quantize `(v * 256).round()` clamped to ±`MAX_STOPS*256` as `i16` LE, deflate level 8, base64 (same helpers as `SegMask`).
  - `StoredFill::log_ratio(&self) -> Option<Vec<[f32; 3]>>`: `None` if `w`/`h` is 0 or above `MAX_FILL_SIDE`, if `bounds()` is `None`, if decoding fails, or if the length is wrong (`decompress_to_vec_with_limit(.., w*h*6)`).
  - `StoredFill::bounds(&self) -> Option<[f64; 4]>`: finite, `x0 < x1`, `y0 < y1`.
  - `impl Serialize for StoredFill`, using the same thread-local interner as `SegMask`: `{model, rect, w, h, grid}` when `data` is interned, else `{model, rect, w, h, data}`. Expose the lookup as `pub(crate) fn interned(data: &str) -> Option<u32>` in `segmask.rs`.
  - `SpotMode::SneakyErase` with `#[serde(rename = "sneakyErase")]`.
  - `Spot.fill: Option<StoredFill>` with `#[serde(default, skip_serializing_if = "Option::is_none")]` (keeps existing settings hashes unchanged).
  - `DevelopSettings::visit_grids(&self, f: &mut impl FnMut(&str))` and `visit_grids_mut(&mut self, f: &mut impl FnMut(&mut String, &mut Option<u32>))`: every `SegMask` (as `visit_seg_masks` reaches them) plus every `Spot.fill`.
  - `DevelopSettings::cap_stored_fills(&mut self)`: clears `fill` (keeping the spot) on non-`SneakyErase` spots, on fills whose `w`/`h` exceed `MAX_FILL_SIDE`, and on every fill after the cumulative `data.len()` passes `MAX_STORED_FILL_BYTES`. Called from `from_untrusted_json`.
  - `pub use stored_fill::{StoredFill, MAX_FILL_SIDE, MAX_STORED_FILL_BYTES};` in `crates/develop/src/lib.rs`.

- [ ] **Step 1: Write the failing tests**

```rust
// crates/develop/src/stored_fill.rs
#[test]
fn log_ratio_round_trips_within_quantization() {
    let stops: Vec<[f32; 3]> = (0..12).map(|i| [i as f32 * 0.3 - 1.5, 0.25, -2.0]).collect();
    let f = StoredFill::from_log_ratio("test@1", [0.1, 0.2, 0.3, 0.4], 4, 3, &stops);
    let back = f.log_ratio().unwrap();
    for (a, b) in stops.iter().zip(&back) { for c in 0..3 { assert!((a[c] - b[c]).abs() <= 1.0 / 256.0); } }
}
#[test]
fn out_of_range_stops_are_clamped_not_wrapped() {
    let f = StoredFill::from_log_ratio("t", [0.0, 0.0, 1.0, 1.0], 1, 1, &[[100.0, -100.0, f32::NAN]]);
    let v = f.log_ratio().unwrap()[0];
    assert!(v[0] > 0.0 && v[0] <= MAX_STOPS && v[1] < 0.0 && v[1] >= -MAX_STOPS && v[2].is_finite());
}
#[test]
fn hostile_fills_decode_to_none() {
    let ok = StoredFill::from_log_ratio("t", [0.0, 0.0, 1.0, 1.0], 2, 2, &[[0.0; 3]; 4]);
    for bad in [
        StoredFill { w: 0, ..ok.clone() },
        StoredFill { w: (MAX_FILL_SIDE + 1) as u32, ..ok.clone() },
        StoredFill { h: 3, ..ok.clone() },
        StoredFill { rect: [0.5, 0.0, 0.5, 1.0], ..ok.clone() },
        StoredFill { rect: [f64::NAN, 0.0, 1.0, 1.0], ..ok.clone() },
        StoredFill { data: "!!".into(), ..ok.clone() },
    ] { assert!(bad.log_ratio().is_none()); }
}
// crates/develop/src/lib.rs tests
#[test]
fn sneaky_erase_spots_serialize_as_sneaky_erase_and_old_spots_keep_their_hash() {
    let plain = DevelopSettings { spots: vec![Spot::default()], ..Default::default() };
    assert!(!serde_json::to_string(&plain).unwrap().contains("fill"));
    let s = Spot { mode: SpotMode::SneakyErase, ..Default::default() };
    assert_eq!(serde_json::to_value(&s).unwrap()["mode"], "sneakyErase");
}
#[test]
fn untrusted_settings_keep_stored_fills_within_the_budget() {
    let big = "A".repeat(MAX_STORED_FILL_BYTES / 2 + 1);
    let fill = StoredFill { model: "t".into(), rect: [0.0, 0.0, 1.0, 1.0], w: 1, h: 1, data: big, grid: None };
    let spot = Spot { mode: SpotMode::SneakyErase, points: vec![Point::new(0.5, 0.5)], fill: Some(fill.clone()), ..Default::default() };
    let heal = Spot { mode: SpotMode::Heal, fill: Some(fill), ..spot.clone() };
    let v = serde_json::to_value(DevelopSettings { spots: vec![spot.clone(), spot.clone(), spot, heal], ..Default::default() }).unwrap();
    let s = DevelopSettings::from_untrusted_json(&v).unwrap();
    assert_eq!(s.spots.len(), 4);
    assert!(s.spots[0].fill.is_some() && s.spots[2].fill.is_none() && s.spots[3].fill.is_none());
}
```

(Match `from_untrusted_json`'s actual return type; drop `.unwrap()` if it returns the settings directly.)

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p lightcraft-develop stored_fill sneaky untrusted_settings_keep`
Expected: compile errors (`StoredFill`, `SneakyErase` not defined).

- [ ] **Step 3: Implement** the items in *Interfaces → Produces* in the listed files. Add `SneakyErase` after `Fill` in `SpotMode`. Fix every broken `Spot { .. }` literal by adding `..Default::default()` (or `fill: None`), and the `crop.rs` match arm.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p lightcraft-develop` then `cargo check --workspace --tests`
Expected: all pass; workspace compiles.

- [ ] **Step 5: Commit**

```bash
git add crates/develop crates/engine/src/cmd/masks.rs crates/pipeline/src crates/ui-egui/src crates/engine/src/media/tests.rs crates/gpu/tests
git commit -m "develop: add Sneaky Erase spot mode and stored fills"
```

---

### Task 2: Stored fills share the catalog's grid table

**Files:**
- Modify: `crates/catalog/src/journal.rs` (`write_snapshot_owned`, ~line 365), `crates/catalog/src/lib.rs` (`resolve_grids` ~line 389, `repair` ~line 1240)
- Test: `crates/catalog/src/tests_grids.rs`

**Interfaces:**
- Consumes: `DevelopSettings::visit_grids` / `visit_grids_mut` (Task 1).
- Produces: snapshots intern `StoredFill.data` into `Catalog.grids` exactly as they intern `SegMask.data`. `repair` resolves or clears stored-fill references the same way; a dangling fill reference clears that spot's `fill` and keeps the spot.

- [ ] **Step 1: Write the failing tests** in `tests_grids.rs`, modelled on `snapshot_deduplicates_shared_grid` and `shared_grid_references_resolve_or_are_repaired`:
  - `snapshot_interns_stored_fills`: two history steps carry the same `StoredFill`; after a snapshot round trip the snapshot's `grids` holds that data once, and both steps' fills compare equal to the original.
  - `a_dangling_fill_reference_clears_the_fill_and_keeps_the_spot`: a snapshot whose spot fill has `grid: Some(99)` past the table; after `repair` the spot is still there, `fill` is `None`, and the repair report mentions a grid reference.

- [ ] **Step 2: Run** `cargo test -p lightcraft-catalog grids`. Expected: the two new tests FAIL.

- [ ] **Step 3: Implement.** Switch the pool/index build in `write_snapshot_owned` from `visit_seg_masks` to `visit_grids`. Switch `resolve_grids` to `visit_grids_mut`: a resolved id fills `data` and clears `grid`; an unresolvable id clears `grid` and, for a stored fill, the whole `fill`. Do this through a callback flag, or a second pass that drops fills with empty `data`. Bump `journal::VERSION` from 13 to 14.

- [ ] **Step 4: Run** `cargo test -p lightcraft-catalog`. Expected: all pass.

- [ ] **Step 5: Commit** `git commit -m "catalog: intern stored fills in the shared grid table"`

---

### Task 3: Render Sneaky Erase spots from stored data

**Files:**
- Create: `crates/pipeline/src/spot_stage.rs`
- Modify: `crates/pipeline/src/spots.rs` (`SpotLayout`, `layout` ~319, `apply` ~387), `crates/pipeline/src/lib.rs` (`mod spot_stage; pub use spot_stage::{SpotStage, spot_stage_image};`), `crates/gpu/src/lib.rs:648-651`
- Test: `crates/pipeline/src/spots.rs` (`mod tests`), `crates/pipeline/tests/it/main.rs` (only if `spot_stage_image` needs a full source to test)

**Interfaces:**
- Consumes: `StoredFill::log_ratio`, `StoredFill::bounds` (Task 1).
- Produces:
  - `SpotLayout.sneaky: bool`: the mode is `SneakyErase` and `fill.log_ratio()` decodes.
  - In `layout`: `SneakyErase` uses offset `Some((0,0))` and pad `2r` like Fill, `heal = false`; `fill = (mode == Fill) || (mode == SneakyErase && !sneaky)`, so an unfilled or undecodable Sneaky Erase spot renders exactly as content-aware Fill.
  - In `apply`, for `sneaky`: `hole = alpha > 0`; `base = lightcraft_inpaint::membrane_fill(bw, bh, 3, &tgt_flat, &hole)`; for each hole pixel, map its centre back to normalized coordinates with the inverse of `frame.norm_to_out(w, h)`, sample the stored ratio bilinearly (clamped to its edges; outside `rect` the ratio is 0), and set `src = base * 2^ratio` per channel, clamped at ≥ 0. Then blend with `alpha` as the other modes do.
  - `pub struct SpotStage { pub img: Rgb32f, pub frame: geometry::Frame, pub ppl: f64 }`
  - `pub fn spot_stage_image(src: &Rgb32f, info: &SourceInfo, s: &DevelopSettings, upto: usize, long_edge: usize) -> Option<SpotStage>`: the **uncropped** frame at `long_edge`, after geometry and `lin_cpu`, with only `s.spots[..upto]` applied, no red eye, and nothing after `lin_cpu` (no exposure, tone or colour). Build it from `plan()` with a cloned settings whose `spots` is truncated to `upto` and whose `red_eye` is cleared, on a request with `apply_crop = false`, then run the same geometry stage `render_impl` runs, then `lin_cpu`. Returns `None` if `upto > s.spots.len()`.
  - GPU: the `Fallback::NotTried` check also covers `SpotMode::SneakyErase`.

- [ ] **Step 1: Write the failing tests** (in `spots.rs mod tests`; reuse `with_spots`, and add a helper `sneaky_spot(stops: f32) -> Spot` that stores a uniform `[stops; 3]` ratio over the spot's own bounding rect):
  - `an_unfilled_sneaky_erase_spot_renders_like_fill`: the same stroke as `SneakyErase` with `fill: None` and as `Fill` gives identical pixels.
  - `a_stored_ratio_brightens_the_hole_relative_to_fill`: with `sneaky_spot(1.0)` the hole's mean is greater than the `Fill` render's mean there, and pixels outside the spot's box are unchanged.
  - `stored_fill_retints_with_white_balance`: render the same scene twice with different per-channel input gains (stand-in for WB) and a non-uniform stored ratio. The ratio of hole to surroundings per channel matches between the two renders within 2 %; in other words, the fill follows the gain instead of keeping the first render's colour.
  - `stored_fill_follows_the_hole_through_a_straighten`: with `sneaky_spot(1.0)`, a straightened (e.g. 5°) and cropped render still has a brighter mean inside the mapped hole than in a ring just outside its box.
  - `sneaky_erase_survives_hostile_spots`: extend `fill_survives_hostile_spots`'s inputs to `SneakyErase` spots, with `fill` set to each bad `StoredFill` from Task 1's `hostile_fills_decode_to_none`; the output stays finite.
  - `spot_stage_image_stops_before_the_spot`: with two Heal spots, `spot_stage_image(.., upto = 1, ..)` differs from `upto = 2` inside spot 2's box and equals it outside both boxes.

- [ ] **Step 2: Run** `cargo test -p lightcraft-pipeline spots`. Expected: the new tests FAIL to compile.

- [ ] **Step 3: Implement** the items in *Produces*.

- [ ] **Step 4: Run** `cargo test -p lightcraft-pipeline` and `cargo test -p lightcraft-gpu` (GPU tests skip where there is no GPU). Expected: all pass.

- [ ] **Step 5: Commit** `git commit -m "pipeline: render Sneaky Erase spots from their stored fill"`

---

### Task 4: `lightcraft-fill`: ONNX weights reader and MI-GAN on candle

**Files:**
- Create: `crates/fill/Cargo.toml`, `crates/fill/src/lib.rs`, `crates/fill/src/onnx.rs`, `crates/fill/src/migan.rs`, `crates/fill/src/fetch.rs`, `crates/fill/tests/it/main.rs`, `tools/migan_reference.py`, `tools/requirements-migan-reference.txt`
- Modify: `Cargo.toml` (workspace dep `lightcraft-fill = { path = "crates/fill" }`), `xtask/src/layers.rs:36-62` (`("fill", Class::Layer(3))`), `NOTICE` (MI-GAN section modelled on the SAM section at lines 33-42: authors, MIT for code and weights, URLs, revision)

**Interfaces:**
- Produces (`lightcraft_fill`):
  - `pub trait Inpaint: Send + Sync { fn id(&self) -> &str; fn inpaint(&self, rgb: &[[f32; 3]], known: &[bool], w: usize, h: usize) -> Result<Vec<[f32; 3]>, Error>; }`. `rgb` is display-encoded 0..1; returns `w*h` pixels with every `known` pixel unchanged. Always compiled, including on wasm.
  - `pub enum Error { Model(String), Missing(PathBuf), Candle(candle_core::Error) /* native only */ }` via `thiserror`.
  - `pub const MODEL_ID: &str = "migan-512@1";`
  - `onnx::read_initializers(bytes: &[u8]) -> Result<Vec<Initializer>, Error>` with `pub struct Initializer { pub name: String, pub dims: Vec<usize>, pub data: Vec<f32> }`. This is a hand-written protobuf walk: ModelProto.graph=7 → GraphProto.initializer=5 → TensorProto dims=1 (packed int64), data_type=2 (FLOAT=1), name=8, raw_data=9 (LE f32), data_location=14 (external must be rejected). Non-FLOAT initializers are skipped. Every length is bounds-checked against the input; there is no recursion depth over 4.
  - `migan::MiGan::load(path: &Path, device: &Device) -> Result<MiGan, Error>` and `MiGan::forward(&self, x: &Tensor) -> Result<Tensor, Error>` (input 1×4×512×512, output 1×3×512×512). `impl Inpaint for MiGan`.
  - `fetch`: `WEIGHTS_FILE = "migan.onnx"`, `FILES: &[FileSpec]` (size, SHA-256 and `max` from *Global Constraints*), `DEFAULT_MIRRORS` (the pinned revision URL), `MIRRORS_ENV = "LIGHTCRAFT_FILL_MIRRORS"`, `mirrors(env: Option<&str>, file: Option<&Path>) -> Vec<String>`, `MODEL_BYTES: u64 = 29_546_882`, `LICENSE_NAME`, `LICENSE_URL`, `is_model_dir(dir: &Path) -> bool`.
  - `pub fn best_device() -> Device` (Metal on macOS, else CPU; as in `crates/segment`).
- Cargo: copy `crates/segment/Cargo.toml`'s target-gated candle and fetch dependency blocks (native-only; Metal on macOS). Licence is the workspace's (MIT OR Apache-2.0). Gate `onnx`, `migan` and `fetch` with `#[cfg(not(target_arch = "wasm32"))]`.

**Network (from MI-GAN `lib/model_zoo/migan_inference.py`, MIT; confirmed against the ONNX graph):**
- `act(x) = clamp(leaky_relu(x, 0.2) * √2, -256, 256)`.
- `Sep(ci→co, down, up, noise)`: depthwise 3×3 pad 1 with bias → act → [down] → pointwise 1×1 no bias → [up] → [+ noise[R,R] broadcast over channels] → act.
- down: depthwise 4×4, stride 2, pad 1, filter `outer([1,3,3,1])/64` on every channel.
- up: zero-stuff ×2 (each input pixel at the top-left of its 2×2 block, zeros elsewhere) → pad top/left 2, bottom/right 1 → depthwise 4×4 no pad, filter `outer([1,3,3,1])/16`.
- Generate the fixed filters in code; don't load `filter_const` or `*.filter.weight` from the file.
- **Write the depthwise convs by hand** (sum of shifted `narrow` × per-channel weight, `broadcast_mul`). candle's grouped `conv2d` runs one conv per group, which is too slow here.
- Channels at resolution R: `min(32768 / R, 512)`.
- Encoder: `fromrgb` (1×1 with bias, act) 4→64 at 512. Blocks b512…b8: `feat_R = Sep(c→c)(x)`, then `x = Sep(c→c', down)(feat_R)`. b4: `feat_4 = Sep(512→512)`, `x = Sep(512→512)` with no down.
- Decoder: b4 `x = Sep(x) + feat_4`, `x = Sep(x)`, `img = torgb(x)` (1×1 with bias, no act). Then for R = 8…512: `x = Sep_up(ci→co, noise1)(x) + feat_R`, `x = Sep(co→co, noise2)(x)`, `img = up(img) + torgb(x)`.
- Weight names: `model.{encoder|synthesis}.b{R}.{fromrgb|conv1|conv2|torgb}.{conv1|conv2}.{weight|bias}`. Read the exact name set from `read_initializers` and match the network's needs. `load` fails with `Error::Model` naming the first missing or mis-shaped tensor.
- Noise maps: the FLOAT initializers with dims `[R, R]` whose name does not start with `model.`, sorted by numeric name, taken in order b8.conv1, b8.conv2, b16.conv1 … b512.conv2. Each one's `R` must match its slot, or `load` fails.
- `inpaint`: resize `rgb` to 512×512 bilinear (half-pixel, no antialias; `upsample_bilinear2d(.., false)`), `known` nearest. Input = `concat([m − 0.5, (2·rgb − 1)·m])`. Output `y` → `(y·0.5 + 0.5)` clamped to 0..1, resized back to w×h bilinear. Composite: known pixels keep their input.

**Reference check:** `tools/migan_reference.py` (onnxruntime + numpy; header in the style of `tools/sam3_reference.py`) builds the synthetic 512×512 input below, runs `migan.onnx`, and writes `result` as raw `512*512*3` u8 bytes to the path in argv. The Rust test builds the same input.
- Pixel `(x, y)`: `r = (x * 255) // 511`, `g = (y * 255) // 511`, `b = 255 if (x // 32 + y // 32) % 2 else 40`.
- Mask: 0 (hole) inside the rectangle x ∈ [192, 320), y ∈ [160, 352), else 255.

- [ ] **Step 1: Write the failing tests** in `crates/fill/tests/it/main.rs`:
  - `garbage_and_truncated_models_fail_to_load`: `MiGan::load` on an empty file, random bytes, and the first 1000 bytes of a valid protobuf header each return `Err`, never panic. These use temp files and need no model.
  - `read_initializers_rejects_out_of_bounds_lengths`: a hand-built protobuf whose `raw_data` length field exceeds the buffer gives `Err`.
  - `migan_matches_the_onnx_reference`: needs `LIGHTCRAFT_FILL_DIR` and `LIGHTCRAFT_FILL_REF`, else `lightcraft_testkit::skip!(Model, "set LIGHTCRAFT_FILL_DIR and LIGHTCRAFT_FILL_REF (tools/migan_reference.py)")`. Run `inpaint` on the synthetic input, quantize to u8, and compare hole pixels with the reference: mean absolute difference ≤ 2.0 levels and max ≤ 16.
  - `inpaint_keeps_known_pixels`: same skip; every `known` pixel of the output equals the input.

- [ ] **Step 2: Run** `cargo test -p lightcraft-fill`. Expected: compile errors.

- [ ] **Step 3: Implement** the crate as specified. Register it in the layers table and the workspace, and write `NOTICE`. Generate the reference locally (the model downloads into the scratchpad, never into git):
```bash
python -m venv /tmp/migan-venv && /tmp/migan-venv/bin/pip install -r tools/requirements-migan-reference.txt
/tmp/migan-venv/bin/python -I tools/migan_reference.py <dir>/migan.onnx <dir>/migan_ref.u8
```

- [ ] **Step 4: Run** `LIGHTCRAFT_FILL_DIR=<dir> LIGHTCRAFT_FILL_REF=<dir>/migan_ref.u8 cargo test -p lightcraft-fill --release`, then `cargo xtask layers` and `cargo xtask roots`. Expected: all pass, with the reference test **running, not skipped**. Record its mean and max difference, and the per-inference time, in the commit message.

- [ ] **Step 5: Commit** `git commit -m "fill: MI-GAN inpainting on candle, weights read from the published ONNX"`

---

### Task 5: Making a fill (engine, synchronous)

**Files:**
- Create: `crates/engine/src/fill.rs`, `crates/engine/src/tests/sneaky_erase.rs`
- Modify: `crates/engine/Cargo.toml` (`lightcraft-fill = { workspace = true }`, not optional), `crates/engine/src/lib.rs` (`mod fill;`, `Session.filler: fill::Filler`), `crates/engine/src/errors.rs:11` (`AiModel::FillModel`), `crates/engine/src/tests.rs` (`mod sneaky_erase;`), `crates/engine/src/cmd/masks.rs` (`spot.add` ~908, `spot.update` ~957)

**Interfaces:**
- Consumes: `spot_stage_image`, `SpotStage`, `spots::layout` (Task 3); `StoredFill::from_log_ratio` (Task 1); `lightcraft_fill::Inpaint`, `MODEL_ID` (Task 4).
- Produces:
  - `pub const CONTEXT: f64 = 3.0;` (crop side over the hole's longer side; tuned in plan 2) and `const HOLE_DILATE: usize = 2;` (px at model scale).
  - `pub(crate) fn make_fill(model: &dyn Inpaint, stage: &SpotStage, spot: &Spot, display_gain: f32) -> Option<StoredFill>`. Steps:
    1. Get the hole from `spots::layout(spot, &stage.frame, w, h, stage.ppl)` (alpha > 0).
    2. Take a square crop of side `CONTEXT × max(hole w, h)`, centred and shifted to stay inside the image (non-square when the image is smaller).
    3. Convert to display with `srgb_oetf(clamp(x · display_gain, 0, 1))` and run `model.inpaint` with the hole dilated.
    4. Convert back with the inverse, and divide by `display_gain`.
    5. Compute the membrane of the crop's hole and `stops = log2((out + 1e-4) / (membrane + 1e-4))` per channel, over the hole's bounding rect.
    6. Encode with `rect` in normalized frame coordinates.
    Returns `None` if the spot has no hole.
  - `pub(crate) fn fill_resolution(native_w: usize, native_h: usize, hole: [f64; 4]) -> usize`: the `long_edge` to render the spot stage at (`hole` is the hole's normalized rect). It is the largest value ≤ `max(native_w, native_h)` at which the hole is ≤ `MAX_FILL_SIDE` px on its longer side.
  - `pub struct Filler { pub dir: Option<PathBuf>, pub mirrors_file: Option<PathBuf>, pub background: bool, model: Option<Arc<dyn Inpaint>>, .. }` with `pub const AVAILABLE: bool = cfg!(not(target_arch = "wasm32"))`, `installed() -> bool`, `require_model() -> crate::Result<PathBuf>` (`EngineError::ModelMissing { model: AiModel::FillModel, msg }`, msg starting `"The Sneaky Erase model is not installed"`), and `#[cfg(test)] pub fn set_model_for_tests(&mut self, m: Arc<dyn Inpaint>)`. It loads `MiGan` lazily from `dir` on first use and caches it.
  - `pub enum FillOutcome { Filled, Queued, ModelMissing, Failed(String) }`
  - `impl Session { pub fn fill_spot(&mut self, id: PhotoId, index: usize) -> FillOutcome }`. In this task it is always synchronous:
    1. `spot_stage_image` at `fill_resolution` from `source_now(id, SourceLevel::Full)`.
    2. `make_fill`.
    3. Write `fill` into spot `index` with `set_develop(id, dd, "Sneaky Erase")`.
    `display_gain` is `2^exposure` of the photo's settings. If the stored-fill budget would be exceeded, the result is `Failed("…too many Sneaky Erase areas on this photo…")` and the spot is left unfilled.
  - `spot.add` with `mode: "sneakyErase"`: no `pick_source`; after the push, `fill_spot`. Result `{index, fill: "filled" | "queued" | "modelMissing" | "failed", message?}`. The spot always stays (unfilled → classical fill).
  - `spot.update` on a Sneaky Erase spot: `move`, `size` or `mode` clears `fill` and calls `fill_spot` again. `feather` and `opacity` keep it.

- [ ] **Step 1: Write the failing tests** in `crates/engine/src/tests/sneaky_erase.rs`. Use `Session::with_demo()` and a fake `struct Stripes;` whose `inpaint` writes vertical black/white stripes (period 4 px) into hole pixels.
  - `a_sneaky_erase_stroke_stores_a_fill`: `spot.add {mode:"sneakyErase", points:[[0.5,0.5]], size:0.03}` returns `fill: "filled"`, the spot has `fill.is_some()` with `model == "stripes"`, and the rendered hole's pixel variance is greater than the same stroke in `fill` mode.
  - `without_the_model_the_spot_stays_and_says_so`: no model, `dir` = an empty temp dir. The result is `fill: "modelMissing"` with a message, the spot exists with `fill: None`, and `spot.refill` (Task 7) later errors with `ErrorKind::ModelMissing(AiModel::FillModel)`; until Task 7, assert via `s.filler.require_model()`.
  - `a_stored_fill_renders_the_same_without_the_model`: fill with `Stripes`, render, drop the model (`Filler::default()` with an empty dir), render again; the images are identical.
  - `a_stored_fill_survives_a_sidecar_round_trip`: write the sidecar packet, read it back with `from_untrusted_json`, and the spot's `fill` is equal.
  - `a_corner_spot_on_a_small_photo_fills_its_hole`: a spot at `[0.01, 0.01]` with size 0.2 on the smallest demo photo gives `fill: "filled"` and `fill.rect` contains the stroke's point.

- [ ] **Step 2: Run** `cargo test -p lightcraft-engine sneaky_erase`. Expected: compile errors.

- [ ] **Step 3: Implement** the items in *Produces*.

- [ ] **Step 4: Run** `cargo test -p lightcraft-engine`. Expected: all pass.

- [ ] **Step 5: Commit** `git commit -m "engine: Sneaky Erase strokes are filled by the model and stored"`

---

### Task 6: Copy, paste, sync and presets never carry another photo's fill

**Files:**
- Modify: `crates/develop/src/presets.rs` (`extract_groups` ~132), `crates/engine/src/cmd/develop.rs` (`develop.paste` ~1169, `develop.pastePrevious`, `develop.sync`; plus every other command that calls `apply_partial` with the Spots group — find them with `grep -n apply_partial crates/engine/src`), `crates/engine/src/fill.rs`
- Test: `crates/develop/src/presets.rs` tests, `crates/engine/src/tests/sneaky_erase.rs`

**Interfaces:**
- Consumes: `Session::fill_spot` (Task 5).
- Produces:
  - `extract_groups` removes `fill` from every spot it emits. Presets, the clipboard and sync never hold pixels.
  - `impl Session { pub fn fill_pending(&mut self, ids: &[PhotoId]) }`: runs `fill_spot` for every Sneaky Erase spot without a fill on each photo (queued in Task 7). It is called after the commit by each paste, sync and preset-apply command, with that command's target photos.

- [ ] **Step 1: Write the failing tests:**
  - presets.rs `extracted_spots_carry_no_stored_fill`: settings with a filled Sneaky Erase spot → `extract_groups(&s, &[SettingsGroup::Spots])` has no `"fill"` key anywhere, and the spot's mode and points are present.
  - engine `pasted_sneaky_erase_spots_are_filled_for_their_new_photo`: with `Stripes`, fill a spot on photo A, `develop.copy {groups:["spots"]}`, select photo B, `develop.paste`. B's spot has `fill.is_some()`, and B's stored data differs from A's (it was computed from B's pixels).
  - engine `moving_a_sneaky_erase_spot_refills_it`: fill, then `spot.update {index:0, move:[0.3,0.3]}`. The new `fill.rect` contains `[0.3,0.3]`, and the old rect did not.

- [ ] **Step 2: Run** `cargo test -p lightcraft-develop presets` and `cargo test -p lightcraft-engine sneaky_erase`. Expected: new tests FAIL.

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run** both test commands again. Expected: PASS.

- [ ] **Step 5: Commit** `git commit -m "engine: copied and synced Sneaky Erase spots are refilled on their new photo"`

---

### Task 7: Background worker, download and model commands

**Files:**
- Create: `crates/engine/src/cmd/fill.rs`, `crates/engine/src/fill/worker.rs`
- Move: `crates/engine/src/segment/download.rs` → `crates/engine/src/download.rs` (generic `Downloader`; gated `#[cfg(not(target_arch = "wasm32"))]` instead of `feature = "sam"`; thread name and log text come from a parameter). Make this move its own commit before the rest.
- Modify: `crates/engine/src/fill.rs`, `crates/engine/src/segment.rs` (use `crate::download`), `crates/engine/src/cmd.rs` (`mod fill;`, `v.extend(fill::specs())`), `crates/engine/src/config.rs` (~125), `apps/lightcraft/src/main.rs:363`, `apps/lightcraft-cli/src/main.rs:727,863,880`, `crates/mcp/src/headless.rs`
- Test: `crates/engine/src/tests/sneaky_erase.rs`

**Interfaces:**
- Consumes: `Filler`, `fill_spot`, `fill_pending` (Tasks 5–6); `lightcraft_fill::fetch::*` (Task 4).
- Produces:
  - `pub fn default_fill_dir() -> Option<PathBuf>`: `$LIGHTCRAFT_FILL_DIR`, else `<config>/models/migan`. `Session::with_default_fill_model(self) -> Self` sets `filler.dir` and `mirrors_file = <config>/models/migan-mirrors.txt`. Called wherever `with_default_sam3_model` is, and in the CLI's sessions at the lines listed.
  - Worker: one thread named `"sneaky-erase"`, modelled on `segment/worker.rs`. It takes `Job { photo: PhotoId, index: usize, spot: Spot /* as it was when queued */, stage_input: (Arc<Rgb32f>, SourceInfo, DevelopSettings), reply }`, runs `make_fill` under `catch_unwind`, and replies `Outcome { photo, index, spot, result: Result<Option<StoredFill>, String> }`. It unloads the model after 10 min idle.
  - With `filler.background = true`, `fill_spot` returns `Queued`. `pub fn fill_poll(&mut self) -> crate::segment::Polled` applies outcomes only if spot `index` of `photo` still exists, is Sneaky Erase, and has the same `points`, `size` and `mode` as `Outcome.spot`. Otherwise it drops the outcome silently. Each applied fill is one `set_develop(.., "Sneaky Erase")`. While the queue is non-empty it keeps one activity-stack task, "Sneaky Erase" (detail: `n` areas left; cancel clears the queue).
  - Without `background` (CLI, MCP, tests), `fill_spot` waits up to 5 min for the worker.
  - Commands (`cmd/fill.rs`), mirroring `segment.model.*` in `cmd/masks.rs:566-640`:
    - `fill.model.status` (query) → `{available, installed, dir, sizeBytes, license, licenseUrl, mirrors, busy, download}`
    - `fill.model.download {acknowledged}` → `{started, installed, downloading}`. Without `acknowledged: true` the error names the size, `LICENSE_NAME` and `LICENSE_URL`.
    - `fill.model.cancel` → `{cancelled}`
    - `spot.refill {index}` → clears `fill`, then `fill_spot`, returning `{index, fill, message?}`. A missing model gives `Err(ModelMissing(FillModel))`.

- [ ] **Step 1: Write the failing tests:**
  - `a_late_fill_for_a_deleted_spot_is_dropped`: `background = true`, `Stripes`. `spot.add` (queued), then `spot.delete {index:0}`, then add a Heal spot at another point (it takes index 0), then wait for the worker and `fill_poll()`. The Heal spot has no `fill`, and the photo's develop settings are unchanged by the poll.
  - `queued_fills_apply_on_poll`: `background = true`. `spot.add` returns `fill: "queued"`; after waiting and `fill_poll()` the spot is filled and `changed` is true.
  - `model_commands_without_the_model`: modelled on `status_and_model_commands_without_the_model` in `tests/segment.rs:46`. Status reports `installed: false`; download without `acknowledged` errors with text containing `"MIT"`; `spot.refill` errors with kind `ModelMissing(AiModel::FillModel)`.

- [ ] **Step 2: Run** `cargo test -p lightcraft-engine sneaky_erase`. Expected: new tests FAIL.

- [ ] **Step 3: Implement**, with the download move as a separate commit first (`git commit -m "engine: share the model downloader between SAM 3 and Sneaky Erase"`), and run `cargo test -p lightcraft-engine segment` after the move to confirm it is behaviour-neutral.

- [ ] **Step 4: Run** `cargo test -p lightcraft-engine` and `cargo test -p lightcraft-mcp -p lightcraft-cli`. Expected: all pass.

- [ ] **Step 5: Commit** `git commit -m "engine: Sneaky Erase runs in the background, with model download and status commands"`

---

### Task 8: Remove panel UI, accessibility and docs

**Files:**
- Create: `crates/ui-egui/src/dialogs/fill_model.rs`, `crates/ui-egui/src/tests/sneaky_erase.rs`, `docs/sneaky-erase.md`
- Modify: `crates/ui-egui/src/panels/right/crop.rs:279-322` (mode row, selected-spot status, Try Again), `crates/ui-egui/src/panels/detail/retouch.rs:124-129,178-183` (mode mapping and result handling), `crates/ui-egui/src/state/dialog.rs:249` (`Dialog::FillModel { error: Option<String> }`), `crates/ui-egui/src/dialogs.rs:489-633` (title, buttons), `crates/ui-egui/src/dialogs/confirm.rs:40-52` (run `fill.model.download {"acknowledged": true}`), `crates/ui-egui/src/app.rs` (`LightcraftApp::new`: `session.filler.background = true`; per-frame `session.fill_poll()` beside `ai_mask_detail` ~556 with 50 ms repaints while busy; `offer_fill_download()` beside `offer_sam_download` ~616), `crates/ui-egui/src/tests.rs`, `crates/ui-egui/tests/it/accessibility.rs`, `docs/parity-checklist.md:274,277`, `docs/mcp.md` (new commands)

**Interfaces:**
- Consumes: `spot.add` / `spot.refill` results and `fill.model.*` (Tasks 5–7); `Session::fill_poll` (Task 7).
- Produces:
  - Mode row order: Remove, Sneaky Erase (`removeMode-sneakyErase`), Content-Aware, Heal, Clone. `app.ui.tool = "sneakyErase"` maps to `mode: "sneakyErase"` in both `retouch.rs` sites.
  - After `spot.add` / `spot.refill`:
    - `fill: "modelMissing"` → `app.offer_fill_download()` (opens `Dialog::FillModel`) plus the toast "Sneaky Erase model not installed: used Content-Aware fill".
    - `fill: "failed"` → toast with the message.
    - A poll that applies a fill → toast "Sneaky Erase finished", announced the same way Find Dust's toast is.
  - Selected Sneaky Erase spot: one status line, one of "Filled by the Sneaky Erase model" / "Filling…" / "Not filled: showing Content-Aware fill". Plus a "Try Again" button (`spotRefill`) running `spot.refill`.
  - `fill_model_body`, modelled on `sam_model_body`: size (`sizeBytes`), folder, licence line and link, progress bar, Cancel, and the by-hand instructions when there are no mirrors.
  - `docs/sneaky-erase.md`: what it does, the model and its licence, where the model goes, that fills are stored with the photo and render without the model, and the commands. It also states that this branch changes the scope decision recorded on `main` (LR-REM-GEN out of scope) and why.
  - Parity checklist: LR-REM-GEN `OOS 🚫` → `P1 🟡`, evidence `cmd:spot.add` (`mode: sneakyErase`), `crates/fill`, note "learned fill (MI-GAN), stored with the spot; no object detection yet". Add a changelog row.

- [ ] **Step 1: Write the failing tests:**
  - `crates/ui-egui/tests/it/accessibility.rs` `sneaky_erase_mode_is_named_selectable_and_reachable_with_tab`: in the Remove panel, the node named "Sneaky Erase" has role Button and is reached by Tab before "Content-Aware". After it is activated, its `selected` state is true.
  - `crates/ui-egui/src/tests/sneaky_erase.rs` `a_missing_model_offers_the_download`: harness with an empty fill dir, tool `sneakyErase`, perform a stroke (reuse the stroke helper in existing retouch tests). `app.ui.dialog` is `Dialog::FillModel { .. }` and a spot exists.
  - Extend `every_interactive_node_has_a_name_in_every_view_and_tool` to include tool `sneakyErase` with a selected Sneaky Erase spot, so the status line and Try Again are covered.

- [ ] **Step 2: Run** `cargo test -p lightcraft-ui-egui sneaky accessibility`. Expected: new tests FAIL.

- [ ] **Step 3: Implement** the items in *Produces*.

- [ ] **Step 4: Run** `cargo xtask ci --quick`. Expected: all checks pass. Then launch the app with a downloaded model (`cargo run --release -p lightcraft -- --control 7980`), take a `ui.screenshot`, read the accessibility tree around the Remove panel, erase a pole in a demo photo, and confirm by eye that the fill blends. Report the per-stroke time.

- [ ] **Step 5: Commit and push**

```bash
git commit -m "ui: Sneaky Erase mode in the Remove panel, model download dialog and docs"
git push origin jjb:jjb-staging
```
