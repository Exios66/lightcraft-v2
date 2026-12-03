# AI fill for the Remove tool — design

Status: for approval · Branch: `jjb` (from `main` at f3aa598)

## Why

The person this is for is a working photographer: Olympic-level equestrian sport first, plus
portraits and concerts. The editing step she can't live without is "remove this and fill it with
whatever was plausibly behind it" — one stroke or one click, and the object is gone. LightCraft has
Remove / Heal / Clone / Fill spots today, but its Fill is classical patch synthesis (PatchMatch over
a membrane start, `crates/inpaint`), which breaks down on exactly her subjects: rails, standards and
fence lines crossing behind a horse, sponsor lettering, crowd, arena texture. A learned fill model
handles those.

"Replace" in her vocabulary means **fill with plausible background**. It does *not* mean typing a
description to generate new content.

## What she removes (the cases this must be good at)

- **Equestrian (main):** jump standards, poles and wings behind the horse; sponsor banners and fence
  branding; ring stewards, judges' booths, spectators; arena clutter. Shot in bursts, so the same
  object recurs across many frames of one fence.
- **Portraits:** stray hairs, blemishes, background clutter (Heal and Find Blemishes already cover
  the smallest).
- **Concerts:** mic stands, cables, crowd heads / phones along the bottom edge, exit signs.

Her areas lean **small to medium**; large areas happen but are the minority.

## Goals

1. A Remove stroke (or an AI-selected object) can be filled by a learned model, producing plausible
   background with structure carried through (lines continue, texture matches).
2. Two models: a **small fast one** (MI-GAN) as the everyday default, and a **large-area one** (LaMa)
   for big holes. *Auto* picks by area; she can force either.
3. Select what to remove by brush, by click on an object, or by typing a phrase — the object
   selector (SAM 3, `crates/segment`) already exists for masks and is reused.
4. **Burst batch:** type a phrase ("jump standard") once and remove it in every selected photo, as a
   background task with progress and cancel.
5. Non-destructive and portable like every other spot: editable, undoable, synced with
   `develop.copy`, rendered identically on any machine, in export, CLI and the web build —
   **without the model being present at render time**.
6. Everything works through registered commands (CLI / MCP / control server), not only the GUI.

## Non-goals

- Text-prompted generation of new content (diffusion models). Not wanted, and far heavier.
- Video object removal (separate project; LightCraft is a photo app).
- Training our own model. We use published weights as-is.
- Shipping weights with the app. They are downloaded on request, like SAM 3.

## Anti-goals (fails even if it technically works)

- Fill that visibly softens a 45 MP file: a 512 px model output pasted in as a blurry patch.
- Waiting on a spinner after each small stroke. Small removals must feel near-instant on a laptop
  CPU (target: under ~1 s for a typical small spot; tuned and measured, not promised).
- A fill that silently becomes something else: if the model is missing or fails, the user is told
  (rule 15), in the GUI and in command results.
- Edits that render differently on a machine without the model, or that change when unrelated
  sliders move.

## Constraints (from `AGENTS.md` and the codebase)

- Pure Rust; inference on `candle` (already used by `crates/segment`, pinned `=0.9.2`). No ONNX
  runtime, no Python, no C++.
- Layering: model code is an L3 crate like `segment` (no egui); commands in `crates/engine`; UI in
  `crates/ui-egui`. `cargo xtask layers` must stay green.
- Clean room (rule 23): port from published papers and permissively licensed reference code only;
  never read GPL-family source. Record provenance in `NOTICE` / `assets/ATTRIBUTION.md`.
- Weights licence must allow download-and-run by users (see *Licences* below).
- Feature names: our own words, no Adobe product / feature names (rule 22).
- Accessibility (rule 21): the new controls are keyboard reachable, named, and announce results.
- `jjb` is a **long-lived line for her own use and is never merged into `main`** (operator's
  decision). It stays compatible with `main` by merging `main` in from time to time; each build step
  is still one reviewable commit (rule 8 in spirit). Because nothing reaches `main`, an unfinished
  step never ships, but every commit on `jjb` should still build and pass checks.
- Work is committed on `jjb` and **pushed to `jjb-staging`** (operator's decision); nothing is
  pushed to `main`, which is only pulled in.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | **LaMa** (Fourier-convolution fill model, ~200 MB) ported to candle | Best on large holes and repeating structure; slower; most porting work |
| B | **MI-GAN** (mobile fill model, ~30 MB) ported to candle | Fast enough for near-instant small spots and the browser build; weaker on big holes |
| C | Improve the classical Fill only | No download, but can't match what she's used to |
| — | Diffusion inpainting | Ruled out: she doesn't need prompted generation; GBs and slow |

**Picked: A + B together** (her call), because her area sizes vary but lean small. B is the
default for small / medium areas; A takes large ones. C (today's classical Fill) stays as the
fallback when no model is installed.

## Design

### 1. Data model: what a spot stores

Today `Spot { mode, points, size, feather, opacity, source_offset }`
(`crates/develop/src/settings.rs`). Two additions:

- **`shape: Option<SegMask>`** — an arbitrary region (from an object click or a phrase), reusing
  `SegMask` from `crates/develop/src/segmask.rs` (quantized logits, deflated, base64, optional
  sub-rect). When set, it defines the area instead of `points`/`size`; `points[0]` stays as the pin.
- **`fill: Option<StoredFill>`** — the model's result, so **rendering never needs the model**
  (the same principle `SegMask` follows for AI masks):
  - `model`: which model and version produced it (`"migan-512@1"`, `"lama@1"`), for display and
    re-run;
  - `rect`: the normalized box the patch covers;
  - `side_w`, `side_h`, `data`: the patch as a **residual** over a membrane (Laplace) fill of the
    hole's boundary, quantized and deflated like `SegMask`.

**Why a residual:** spots run in the scene-linear stage after white balance and before exposure
(`lin_cpu` in `crates/pipeline/src/lib.rs`). If she later changes white balance, a stored colour
patch would no longer match its surroundings. Storing *structure* (model output minus the smooth
membrane fill the boundary implies) and re-solving the membrane at render time means the fill
re-tints with the photo, and only the structure is frozen. *(Builder may revisit if it measures
worse; the requirement is "stays consistent after upstream edits".)*

Mode: a new **`SpotMode::SneakyErase`**, shown as **Sneaky Erase** (her name for the feature) and
serialized as `"sneakyErase"` (explicit serde rename; the enum's other modes stay lowercase) —
"remove with the fill model". It renders from `fill` when present, and falls back to classical `Fill` behaviour when
`fill` is absent (e.g. a sidecar written by a machine that never ran the model) — with a visible
"not yet filled" state on the spot.

Limits (hostile input): cap the stored patch side (e.g. 1024, like `segmask::MAX_SIDE`) and the
number of spots with stored fills; add the inputs to the crash sweeps.

### 2. Models (`crates/fill`, new L3 crate, beside `segment`)

- Two candle ports behind one trait: `fn fill(image: &Rgb32f, hole: &Mask) -> Result<Rgb32f>`.
- **Context crop:** crop a window around the hole (hole bbox × ~2–3, tuned), resize to the model's
  input (512 for MI-GAN; LaMa runs at a resolution chosen so the hole is ~≤ half the crop), run,
  resize back.
- **Detail recovery** (the anti-blur requirement): the model's output supplies low/mid frequencies;
  high-frequency texture comes from the existing PatchMatch completion (`craft_develop::inpaint`)
  guided by the model output, or a frequency-split blend. This is the main knob the tuning loop
  (§6) works on.
- **Model choice (*Auto*):** by hole size in model-input pixels; threshold tuned in §6. User override:
  Auto / Fast / Large area.
- Downloads: same pattern as SAM 3 (`crates/segment/src/fetch.rs`, `crates/engine/src/segment/`):
  explicit user consent showing the model's licence, configurable mirrors, hash-verified, a model
  folder the user can also fill by hand. Cargo feature gate like `sam`.
- Runs on one worker thread off the UI; the desktop app gets results by polling, CLI/MCP wait.

### 3. Selection

- **Brush / click-circle:** existing Remove gestures; switching mode to *Sneaky Erase* uses the model.
- **Object click:** reuse SAM 3 point prompts (`Sam3::segment_clicks`) inside the Remove tool;
  the resulting `SegMask`, slightly dilated (edges, shadows — amount tuned), becomes `shape`.
- **Phrase:** reuse `Sam3::segment_text`; every instance found becomes one spot (she can delete
  the ones she wants to keep).
- SAM 3 is a separate, larger download (3.4 GB). The brush path must work with only the fill
  model installed.

### 4. Burst batch

- Command `spot.sneakyEraseAll { photos, phrase, model }`, shown as **Sneaky Erase in Selected Photos**: for each photo,
  run phrase selection, add *Sneaky Erase* spots, run fills. One activity-stack task with progress and
  cancel (`docs/background-tasks.md`); one undo step per photo; a result listing per photo what was
  found and removed, and which photos found nothing.

### 5. Commands, UI, accessibility

- Engine commands: `spot.add` gains `mode: "sneakyErase"`, `shape`, `model`; `spot.refill` re-runs a
  spot (new seed / other model); `fill.model.status` / `fill.model.download` mirror
  `segment.model.*`; plus §4's batch command. Errors use `ErrorKind::ModelMissing`.
- Remove panel: mode row gains the new mode; a model chooser (Auto / Fast / Large area); "Select
  object" and "Find by description" entries; per-spot "Try again". A pending fill shows a progress
  state on its pin, not a frozen canvas.
- All new controls named via the translation system (English keys only), reachable by Tab,
  announced results ("Filled 3 areas", "Fill model not installed — used classical fill").
- `docs/parity-checklist.md`: LR-REM-GEN / LR-REM-PEOPLE move from OOS with a note that the scope
  decision changed and why; LR-REM-DETECT gains the phrase selection.

### 6. Measuring quality (the tuning loop)

A fixed benchmark so changes can be kept or discarded on evidence:

- A set of test photos of our own (or permissively licensed), with **synthetic holes over known
  content**: thin rails, poles, lettering, crowd, arena sand, skin, sky — small / medium / large.
- Score each fill against the hidden ground truth (e.g. PSNR + an edge-continuity score + a
  high-frequency energy ratio that penalises blur), plus wall-clock per fill.
- `cargo xtask fill-bench` *(placeholder)* prints one number per category and an overall score.
- The autoresearch loop tunes: context-crop factor, Auto threshold, detail-recovery blend, mask
  dilation. One parameter change per iteration; keep only improvements.

### 7. Testing (per `AGENTS.md` rules 27–32)

- Behaviour tests with relations, not exact values: a filled hole is closer to ground truth than the
  classical fill on structured cases; the stored residual re-tints when white balance changes; a
  photo with stored fills renders the same with and without the model installed; missing model →
  classical fill + a reported message.
- Model tests that need weights use `lightcraft_testkit::skip!` when absent.
- Hostile inputs (oversized / malformed `fill` / `shape` data) in the crash sweeps.

## Build order (each a reviewable step)

1. `Spot.shape` + `Spot.fill` + `SpotMode::SneakyErase` data model and rendering from stored data
   (with a fake "model" in tests). No model yet.
2. MI-GAN port + download + worker + `spot.add mode: sneakyErase` (brush path end-to-end).
3. Benchmark harness (§6) and first tuning pass (detail recovery).
4. LaMa port + Auto choice — **only once its weights licence is settled** (see *Licences*).
5. Object click and phrase selection inside Remove.
6. Burst batch.
7. UI polish and accessibility pass; parity-checklist and docs.

## Licences

Checked 2026-12-03 from the projects' own licence files, READMEs and papers (no GPL-family source
read).

| | MI-GAN | LaMa (big-lama) |
|---|---|---|
| Code | MIT (Picsart AI Research) | Apache-2.0 (advimman/lama) |
| Weights | **MIT, stated by the authors** (`LICENSE-WEIGHTS`) | **Not stated by the authors.** The Apache-2.0 tags on Hugging Face copies were added by the people who uploaded them, not by Samsung or the paper's authors |
| Use | `migan_512_places2` only. Not the face variant (`migan_256_ffhq`): FFHQ images are partly non-commercial | `big-lama`, 51M params, about 200 MB |
| Training data | Places365-Standard | Places365-Challenge |

- **MI-GAN is clear to use.** Its weights are downloaded on request, and the licence is shown before
  download, as with SAM 3.
- **LaMa waits for its authors (operator's decision).** We build on MI-GAN first and ask the LaMa
  authors (an issue on `advimman/lama`) to state a licence for the checkpoints. LaMa is added only
  once they do. Until then the large-area slot uses MI-GAN at a larger context plus detail
  recovery.
- Neither project says its training dataset restricts the weights. Whether Places365's terms reach
  trained weights is a legal question this document doesn't settle.

## Decisions from the design review

Settled by the author (marked as such so they can be overridden):

- **Weights source (author's call):** MI-GAN downloads by default from its first author's own Hugging
  Face repository (`andraniksargsyan/migan`, MIT), pinned by hash. No storytold hosting, so nothing
  is published by us. That repository has ONNX files only, so `crates/fill` reads the weights out of
  the ONNX graph's initializers with a small pure-Rust protobuf reader. The network itself is written
  in candle; there is no ONNX runtime. User-set mirrors and a hand-filled model folder still work.
- **SAM 3 stays as it is:** it has no default download (Hugging Face gates it per user). So the
  brush / circle path must be complete without SAM 3. Object click, phrase and burst batch need SAM 3
  set up by hand and say so when it isn't.
- **Storage budget (author's call):** a stored fill is kept at **source resolution up to 1024 px a
  side**. Her typical small spots fit, so they cost no extra render time. Larger spots store 1024 px
  and rebuild fine detail at render time on the CPU (as Fill does today). Patches live in a shared
  table like `SegMask` grids (snapshots, undo), with a per-photo cap (32 MB, tunable). Sidecars carry
  them inline up to that cap; beyond it the sidecar's spot is "not yet filled".
- **Copy / sync / presets (author's call):** a stored fill belongs to the photo it was computed on
  (it records the photo's id and a digest of its input). Pasted onto another photo, the spot arrives
  "not yet filled" and, if the model is installed, is re-filled there as a background task (the same
  machinery as the burst batch). It never shows another photo's pixels.
- **CLI and MCP (author's call):** both enable the fill feature (MI-GAN is ~30 MB of weights and a
  small amount of code), so `spot.add mode: sneakyErase` works headless. SAM's wiring is unchanged.
- **Browser (author's call):** the web build renders stored fills; running the model in the
  browser is out of scope for now.
- **Where code lives (author's call):** `crates/fill` and any guided-PatchMatch changes stay in this
  repository on `jjb`. Session access covers only this repository, so a craft-libs move (rule 9)
  is a later, separate step. PRs will say so.
- **Instance separation:** phrase selection uses `Sam3::detect`'s separate instances (one spot
  each), not the merged `segment_text` mask.

## Open items

- ~~Feature and mode names~~ — settled: **Sneaky Erase** (operator's choice; our own words, rule 22). The
  batch is *Sneaky Erase in Selected Photos* (author's call).
- The LaMa weights licence (asked of the authors; see *Licences*).
- **Benchmark photos (operator: decide later).** The tuning loop starts on our own or permissively
  licensed photos; whether some of her photos are used privately is revisited once the first
  version works. Her photos never go into git.
- The scope change (generative-remove rows marked out of scope on `main`) is recorded in this
  branch's parity checklist.

## Left to the builder

- Exact context-crop factor, Auto threshold, dilation amount, quantization of the residual — tuned
  by §6, not chosen up front.
- Whether detail recovery uses PatchMatch guidance or a frequency split (whichever scores better).
- GPU acceleration (Metal via candle on macOS, as SAM 3 does) once the CPU path is right.
