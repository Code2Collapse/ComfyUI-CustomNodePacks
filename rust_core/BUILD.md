# c2c_rust_core: optional native core (build recipe and parity)

`c2c_rust_core` is an **optional** PyO3 + Rayon extension. Without it, every node runs its Python path, which is
the reference. No wheel ships with the pack. Licence: Apache-2.0, the same as the repository. The dependencies
(pyo3, numpy, rayon) are MIT or Apache-2.0.

## Build (reproducible: `--locked` to the committed `Cargo.lock`)

Requirements:

- A Rust toolchain from rustup. Measured with rustc and cargo 1.100.1.
- maturin `>=1.7,<2`. Measured with 1.16.0. Keep it in its own venv. It does not have to be in the ComfyUI Python.

### Linux (measured 2026-12-21 on gpu96, CPython 3.12.14)

```bash
python3 -m venv ~/venvs/maturin && ~/venvs/maturin/bin/pip install "maturin>=1.7,<2"
cd ComfyUI-CustomNodePacks/rust_core
~/venvs/maturin/bin/maturin build --release --locked -i /path/to/comfyui/python --out dist
/path/to/comfyui/python -m pip install --force-reinstall --no-deps dist/c2c_rust_core-*.whl
```

If maturin is installed in the ComfyUI Python itself, these do the same:

- `python rust_core/build_rust.py`, with `--no-install` to build only.
- `bash rust_core/build_rust.sh /path/to/python`.

### Windows (recipe; NOT RUN, because this machine has no Rust toolchain)

```powershell
winget install Rustlang.Rustup        # then: rustup default stable-x86_64-pc-windows-msvc
                                      # needs the MSVC build tools ("Desktop development with C++")
py -m venv $env:USERPROFILE\venvs\maturin
& $env:USERPROFILE\venvs\maturin\Scripts\pip install "maturin>=1.7,<2"
cd ComfyUI-CustomNodePacks\rust_core
& $env:USERPROFILE\venvs\maturin\Scripts\maturin build --release --locked -i C:\path\to\python_embeded\python.exe --out dist
C:\path\to\python_embeded\python.exe -m pip install --force-reinstall --no-deps (Get-ChildItem dist\c2c_rust_core-*.whl | Select-Object -Last 1)
```

`build_rust.py` runs the same steps on any OS. The wheel is built per interpreter (cp310 to cp313, no abi3).
`ci_wheels.proposal.yml` is a proposed GitHub Actions job (manual trigger, artifacts only). It is **not active** and
has never run.

Check after installing:
`python -c "import c2c_rust_core as m; print(m.PARITY_VERSION)"` prints `2`.

## Parity with the Python reference (L9.607)

Python routes a primitive to the native core only when the installed wheel has `PARITY_VERSION >= 2`. Older wheels
clamp values or use other algorithms, so with them the Python path runs. Measured on gpu96 (CPU only, OpenCV 5.1.0,
numpy 2.5.4, torch 2.14.1). Test file: `tests/test_l9607_rust_parity.py` (local, not pushed).

| Kernel | Python reference | Result | Speed (native vs Python, 32 threads) |
|---|---|---|---|
| `morph_batch_rs` | `utils._morph_pool`: erosion is `1 - maxpool(1 - x)`, no clamp | **bit-identical** (HDR and in-range) | 2.0-2.6x |
| `trimap_batch_rs` | `utils.mask_to_trimap` | **bit-identical**; it already was, so no change | 3.4-3.8x |
| `hole_fill_despeckle_batch_rs` | `refine_node._hole_fill`: `clip(0, 1)` | **bit-identical** | 3.6x |
| `bidir_flow_median_fuse_v2_rs` | `_temporal_smooth.smooth_alpha_bidir_median` | **bit-identical**, including the `frames_blended` count | 2.5-2.8x (DIS flow is shared) |
| `guided_filter_batch_rs` | `refine_node._guided_filter_torch` | within float rounding: see note 1 | 2.3-3.6x |
| `edge_despill_extend_iter_batch_rs` | `AlphaDespillEdgeProC2C` Python despill + iterative extend | max abs 7.2e-7, rel 4.0e-7 at 1080p HDR (test bound 2e-6 x max(1, abs value)) | 5.4x |

1. The guided filter's box means come from torch `conv2d`. It adds k² float32 products in its own order, and the
   variance is a difference of nearly equal numbers. That order cannot be reproduced. The native kernel adds the
   same float32 products in float64. The test therefore requires the native result to be at least as close to a
   float64 run of the same Python algorithm as the Python float32 path is (plus 1e-6).

   Measured at 1080p:

   | Settings | Native vs float64 | Python vs float64 | Native vs Python |
   |---|---|---|---|
   | r=8, eps=1e-4 | 3.1e-7 | 3.4e-5 | 3.4e-5 |
   | r=4, eps=1e-5 | 9.5e-7 | 3.1e-6 | 3.7e-6 |

   Every caller clamps the result to [0, 1] afterwards.

2. Temporal flow_bidir_median: `cv2.remap` on float maps is not the same function in OpenCV 4.x and 5.x.

   - OpenCV 4.11.0 (Windows) rounds the map to 1/32 px and uses table weights.
   - OpenCV 5.1.0 (Linux) uses the exact fraction and fused multiply-adds.
   - The two can differ by up to 0.03 per sample.

   The kernel has both variants. `_temporal_smooth._native_remap_variant()` probes the installed `cv2.remap` once
   and picks the variant that reproduces it bit for bit. If neither does, the Python path runs.

   `cv2.resize` INTER_LINEAR (the y weight is not clamped at the borders) and `cv2.blur` 3x3 (double sums,
   REFLECT_101) gave the same bits on both OpenCV versions.

3. The despill arithmetic and the reached-only band are the same float steps as the Python path. Only the 3x3
   `conv2d` summation order differs.

### Not in parity (by design; the Python path stays the default without a wheel)

- `clean_plate_fill_rs` and `beauty_skin_soften_rs` (VFXCleanPlateProC2C / VFXBeautySkinPrepC2C, "Rust 32f") are
  the nodes' main algorithms. The OpenCV fallback is a different method:
  - Clean plate: Telea inpaint.
  - Beauty: `cv2.bilateralFilter` with other sigmas and a mask-5 distance transform.

  The fallback cannot be made equal without changing the Windows output, so the two backends give similar but not
  identical results. The report's `backend` field says which one ran.
- `inward_edt_feather_batch_rs` computes an exact Euclidean distance transform. The fallback uses
  `cv2.distanceTransform(DIST_L2, 5)`, an approximation, or a hard mask in the temporal_median_bg mode.
- `preserve_hdr` (appended optional input on both nodes, default off, X13):
  - Off: output is bit-identical to before (outputs and report text).
  - On: the beauty node clamps only the lower bound; its native kernel takes `preserve_hdr=True` (`PARITY_VERSION` 2).
  - On, clean plate: every fill (native, hybrid, fallback) stays inside the per-channel [min, max] of the known ring
    (the unmasked pixels within radius r + 2 of the hole, r = clamp(smooth_iters // 3, 3, 15)).
    - Fallback: Telea per channel on a 16-bit affine map of that range, mapped back and clamped. Scale/offset
      equivariance is approximate: float32 rounding of a scaled plate can move a ring pixel by one 16-bit code, and
      Telea's gradient term spreads that over the hole. Observed (not a proven bound): up to 3 codes (3/65535 of the
      ring range, < 5e-5) over a 720-case sweep (4 plate types x 4 masks x r 3/9/15 x 15 scales; worst 3.03 codes),
      2 codes on a 1 px line through a 0..50 gradient at smooth_iters 45, scale 0.01.
    - Native: Python normalises the plate per channel to the ring range, calls `clean_plate_fill_rs(...,
      preserve_hdr=True)`, maps back and clamps. Texture / grain amplitudes (grain cap 0.06) are therefore relative
      to the ring range, and the fill scales with the input. The Rust ABI is unchanged (`PARITY_VERSION` stays 2).
    - Hybrid: 0.45 x fallback + 0.55 x native, both clamped, so in range.
