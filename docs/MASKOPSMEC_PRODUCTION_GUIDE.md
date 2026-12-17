# MaskOpsMEC + LatentMaskOpsC2C — Production VFX Artist Guide

End-to-end reference for production rotoscoping, ornament/bead preservation, hair matting, Sapiens2 part isolation, Pen/CoTracker3 patch tracking, and 32px MiniMax H3 latent masking.

---

## 1. Quick Start — 4 Studio Tabs & Presets

Open the **Mask + Matting — 4-Step VFX Studio** window on `MaskOpsMEC` (double-click the viewer or click **Open Studio**).

| Quick Preset | Best For | What It Sets |
|---|---|---|
| **H3 Binary** | MiniMax H3 / Wan / LTX video inpainting & character replacement | `onyx` + `vitmatte` + `output_mode=hard` + `temporal_stabilise=on` |
| **Hair Comp** | Soft alpha compositing (hair, fur, motion blur, Nuke/After Effects) | `onyx` + `vitmatte` + `output_mode=soft` + `fg_decontam` |
| **Fast Roto** | Quick silhouette / garbage matte | `onyx` + `matter=none` + `min_blob_px=64` |
| **Patch Roto (CT3)** | Tracking a **specific painted/Pen-drawn patch** (scar, tattoo, chest skin, prop) without SAM grabbing the whole body | `sapiens_pipeline=cotracker3_patch` + `matter=vitmatte` |

---

## 2. Viewer Tools & Shortcuts

| Tool | Key | How to Use |
|---|---|---|
| **Pick** | `W` | Click or drag on the subject (positive). **`Alt+Click` or `Alt+Drag`** on ornaments/jewelry/clothes to add **tracked negative cuts** (output on `cut_mask`!). |
| **Point** | `P` | Precise single positive (`Click`) or negative (`Alt+Click`) SAM 3.1 prompt dots. |
| **Box** | `R` | Drag bounding box around subject (`Alt+Drag` = negative exclude box). |
| **Brush / Erase** | `B` / `E` | Paint exact mask area (`B`) or hard-cut ornaments/beads (`E`). |
| **Lasso** | `L` | Freehand closed polygon selection. |
| **Pen (Bezier Spline)** | `N` | Photoshop-style cubic Bezier roto: click to place anchors, drag for smooth tangent handles, `Alt+Drag` to break cusp, click curve to insert point, right-click anchor to delete. Toggle **`+ Add / − Subtract (X)`**, press **`Enter`** to commit. |
| **Color Key** | `K` | Click a color (e.g. skin tone). Adjust floating **`ΔE`** slider (`2–36`, default `10`), **`Flood / Global`**, and **`Exact (L*1.35) / L*a*b* / Chroma`** to separate fair vs dark skin cleanly. |
| **Zoom / Pixel HUD** | Wheel / `Fit` | Zooms smoothly; at **`>= 2×`** switches to **Nuke-style crisp nearest-neighbor pixels** with live **`X, Y · R G B · Zoom%`** readout. |

---

## 3. Four Production Workflows

### Workflow A — Body / Skin Mask Minus Ornaments & Beads (Zero Bleed!)
1. Scrub to the clearest frame (Frame 0 or mid-frame — `tracking_direction = bidirectional` tracks backward and forward automatically).
2. Use **Pick (`W`)**: click the body/skin.
3. **`Alt+Click`** (or `Alt+Drag`) on every necklace, rudraksha bead, armband, gauntlet, and dhoti/clothing you want **preserved**.
4. If the shot turns or shifts later, scrub to that frame, click **`+ Add Anchor`**, and place a correction point/cut.
5. Click **`Preview 17 frames`** → verify **`Result` / `Alpha` / `Overlay`** → click **`Render full shot`**.
6. **Preserving tiny beads in MiniMax H3 (32×32 latent tokens)**:
   - Wire `MaskOpsMEC` **`alpha`** → `LatentMaskOpsC2C` **`mask`**.
   - Wire `MaskOpsMEC` **`cut_mask`** (29th output) → `LatentMaskOpsC2C` **`protect_mask`**.
   - Keep `small_detail_mode = "subtoken_hybrid (VFX comp)"` (default): large ornaments lock to `0.0` in latent space, while tiny 8×8 beads let H3 generate seamless skin right up to the bead with **zero 32×32 square halo**, and `comp_mask` / `subtoken_restore_mask` restores the 100% original crisp beads after VAE decode!
   - *(If you are NOT doing a post-decode pixel comp, switch `small_detail_mode = "any_pixel_lock (latent lock)"` to lock even 2×2 bead tokens to `0.0` directly in latent space.)*

### Workflow B — Track a Specific Patch Only (Pen Spline / Brush + CoTracker3)
When SAM 3.1 keeps grabbing the entire character but you only want a specific chest patch, cheek zone, or prop:
1. Click **`Patch Roto (CT3)`** (or set `sapiens_pipeline = cotracker3_patch`).
2. Draw your exact zone with **Pen (`N`)** or **Brush (`B`)** (and **`Erase (E)`** / **`− Subtract`** for any beads inside it).
3. *(Optional)* Scrub to a later keyframe where the actor turns and refine the Pen/Brush mask — **`track_patch_video_multikey`** hits every keyframe **100% pixel-exact** and smoothly blends between them!
4. Hit **`Preview 17 frames`** or **`Render full shot`**.

### Workflow C — Sapiens2 Anatomical Body-Part Isolation & Cryptomatte
1. Open the **`2 Sapiens2`** tab in Studio.
2. Pick `part_layers` (`sapiens2-0.4b` for speed, `sapiens2-1b` / `sapiens2-5b` for production precision) and tick **`auto_download`** if weights aren't yet in `models/sapiens2/`.
3. Enter `part_select` using natural names, `@groups`, or exclusions (spaces or commas both work):
   - `@skin -@hands` — all visible skin except hands
   - `@arms` or `arms` — both upper & lower arms
   - `@body -@clothes -@head` — torso + limbs without clothes or head
   - `Face_Neck, Upper_Lip, Lower_Lip` — exact face/lip isolation
4. Choose `sapiens_pipeline` + `sapiens_op`:
   - `sam_plus_sapiens_per_frame` + `keep_only` — intersects SAM 3.1 with Sapiens2 every frame before ViTMatte.
   - `sam_plus_sapiens_per_frame` + `subtract` — subtracts Sapiens2 parts (e.g. `@clothes` or `@hands`) and unions them into **`cut_mask`**!
   - `sapiens_seed_to_sam` — Sapiens2 isolates the exact part on the seed frame → SAM 3.1 tracks it across the clip.
5. Set `cryptomatte_path` (e.g. `shot01_parts.exr`) to export **16-bit half-float EXR Cryptomatte** layers per body part for Nuke!

### Workflow D — Stopping Temporal Chatter & Flicker
- **`temporal_stabilise = True`** (default on ONYX): runs **motion-compensated bidirectional DIS optical flow median** (`t-1 → t` and `t+1 → t`) with cinema-grain tolerance (`PHOTO_TOL = 0.08`) — kills single-frame SAM3 bleed pops without smearing moving arms.
- For extra-noisy dark shots: turn on **Pre-Key Grade** (`auto_clip_normalize` — lifts dark footage ONLY for SAM/matting while keeping your output plate 100% untouched!) and set `temporal_smooth = flow_bidir_median`.

---

## 4. Parameter Info Previews (Every Node)
Hover any parameter label on **any C2C or MiniMax H3 Suite node** to pop up the live **Parameter Info Card** showing its type, min/max range, default value, plain-English description, and a 1-click **`Reset`** button when modified.
