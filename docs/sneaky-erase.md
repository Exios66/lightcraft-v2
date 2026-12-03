# Sneaky Erase

Sneaky Erase is a mode of the Remove tool (Remove panel, between Remove and Content-Aware). Paint
over a distraction and a small learned model (MI-GAN) fills the area from what is around it.

## Scope decision

The parity checklist recorded generative remove (LR-REM-GEN) as out of scope on `main`. This branch
changes that decision: LR-REM-GEN is now P1 🟡. The photographers who use LightCraft need removal
that fills in what was behind the object, the model is MIT-licensed and small (about 30 MB), and the
fill is stored with the spot, so rendering stays deterministic and never needs the model. There is no
object detection yet.

## How it works

- The stroke is a normal Remove spot (`mode: "sneakyErase"`). The model's fill is made once and
  stored with the spot, in the photo's settings: it is copied, synced, undone and exported with them.
- Rendering, export and the CLI use the stored fill and never load the model. A photo opened on a
  machine without the model looks the same.
- A spot with no fill (the model is missing, or the fill failed or is still being made) renders as
  Content-Aware fill, and the app says so: the selected spot's status line reads "Filled by the
  Sneaky Erase model", "Filling…" or "Not filled: showing Content-Aware fill". "Try Again" makes the
  fill again.
- A photo keeps at most 32 MiB of stored fills, and one fill is at most 1024 px on a side.

## The model

The weights are MI-GAN's `migan.onnx` (29,546,882 bytes) from Picsart AI Research, under the MIT
licence for the weights: <https://github.com/Picsart-AI-Research/MI-GAN/blob/main/LICENSE-WEIGHTS>.
They are not part of LightCraft and are never downloaded without your agreement: the first stroke
without the model opens a dialog with the size, folder and licence, and Download starts it (Cancel
keeps what arrived and resumes later).

Where the model goes: `<config>/models/migan/migan.onnx`, or the folder named by the
`LIGHTCRAFT_FILL_DIR` environment variable. To install by hand, put `migan.onnx` there.

## Commands

- `spot.add {mode: "sneakyErase", points, size?, feather?, opacity?}`: result field `fill` is
  `filled`, `queued`, `modelMissing` or `failed`.
- `spot.refill {index?}`: make the fill again (one undo step).
- `fill.model.status`, `fill.model.download {acknowledged: true}`, `fill.model.cancel`.

See [mcp.md](mcp.md) for the agent interface.
