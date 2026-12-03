"""Reference output for the Rust MI-GAN port (crates/fill/tests/it/main.rs).

Runs the published migan.onnx with onnxruntime (CPU) on a synthetic 512x512 image and writes the
model's `result` as raw bytes: 512*512 pixels, row-major, 3 bytes (R, G, B) each. The Rust test
builds the same input and compares the hole pixels. Usage (needs onnxruntime and numpy):
    python -I tools/migan_reference.py <dir>/migan.onnx <dir>/migan_ref.u8
    LIGHTCRAFT_FILL_DIR=<dir> LIGHTCRAFT_FILL_REF=<dir>/migan_ref.u8 cargo test -p lightcraft-fill --release
The model file is only parsed and run here; keep it and the output out of the repository.
"""
import sys, time
import numpy as np
import onnxruntime as ort

model_path, out_path = sys.argv[1], sys.argv[2]
N = 512

# Pixel (x, y): red ramps with x, green with y, blue is a 32-pixel checkerboard.
y, x = np.mgrid[0:N, 0:N]
r = (x * 255) // 511
g = (y * 255) // 511
b = np.where((x // 32 + y // 32) % 2 == 1, 255, 40)
image = np.stack([r, g, b])[None].astype(np.uint8)  # 1x3xHxW
# Mask: 255 where the image is known, 0 in the hole x in [192, 320), y in [160, 352).
mask = np.full((1, 1, N, N), 255, dtype=np.uint8)
mask[:, :, 160:352, 192:320] = 0

sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
t = time.time()
(result,) = sess.run(["result"], {"image": image, "mask": mask})
print(f"onnxruntime: {time.time() - t:.2f} s, result {result.shape} {result.dtype}", file=sys.stderr)
assert result.shape == (1, 3, N, N) and result.dtype == np.uint8
with open(out_path, "wb") as f:
    f.write(np.ascontiguousarray(result[0].transpose(1, 2, 0)).tobytes())
