// SPDX-License-Identifier: Apache-2.0
// Part of ComfyUI-CustomNodePacks (Code2Collapse); same licence as the repository (LICENSE).
use numpy::{
    IntoPyArray, PyArray3, PyArray4, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::VecDeque;

// ─────────────────────────────────────────────────────────────────────────────
// 1. Reflect index + O(1) Monotone-Deque 1D Sliding Min/Max (radius-independent!)
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn reflect_idx(mut i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let max_i = (n - 1) as isize;
    while i < 0 || i > max_i {
        if i < 0 {
            i = -i;
        } else {
            i = 2 * max_i - i;
        }
    }
    i as usize
}

/// Exact O(1)-per-pixel 1D sliding max (or min when is_max=false) with reflect padding.
fn slide_extrema_1d(src: &[f32], dst: &mut [f32], radius: usize, is_max: bool) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let r = radius as isize;
    let total = n + 2 * radius;
    let mut dq: VecDeque<(usize, f32)> = VecDeque::with_capacity(2 * radius + 2);
    let win = 2 * radius + 1;

    for pos in 0..total {
        let s_idx = reflect_idx(pos as isize - r, n);
        let val = src[s_idx];
        if is_max {
            while let Some(&(_, back_v)) = dq.back() {
                if back_v <= val {
                    dq.pop_back();
                } else {
                    break;
                }
            }
        } else {
            while let Some(&(_, back_v)) = dq.back() {
                if back_v >= val {
                    dq.pop_back();
                } else {
                    break;
                }
            }
        }
        dq.push_back((pos, val));
        if pos + 1 >= win {
            let out_i = pos + 1 - win;
            while let Some(&(front_p, _)) = dq.front() {
                if front_p < out_i {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            dst[out_i] = dq.front().unwrap().1;
        }
    }
}

/// Exact separable 2D reflect-padded morphological max (dilate) or min (erode) on a single [H, W] plane.
fn morph_2d_plane(src: &[f32], h: usize, w: usize, radius: usize, is_max: bool) -> Vec<f32> {
    if radius == 0 || h == 0 || w == 0 {
        return src.to_vec();
    }
    // Horizontal pass
    let mut tmp = vec![0.0f32; h * w];
    for y in 0..h {
        let roff = y * w;
        slide_extrema_1d(&src[roff..roff + w], &mut tmp[roff..roff + w], radius, is_max);
    }
    // Vertical pass (column chunks for cache efficiency)
    let mut out = vec![0.0f32; h * w];
    let mut col_in = vec![0.0f32; h];
    let mut col_out = vec![0.0f32; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = tmp[y * w + x];
        }
        slide_extrema_1d(&col_in, &mut col_out, radius, is_max);
        for y in 0..h {
            out[y * w + x] = col_out[y];
        }
    }
    out
}

/// Reflect-padded k x k box mean written as torch's conv2d with a 1/k^2 kernel computes it: the sum of the f32
/// products x * kw. The sum runs in f64 (a sliding window, O(1) per pixel), so it is the exactly rounded value of
/// that sum; torch adds the same products in f32 in its own order, so the two differ only by torch's rounding.
fn box_mean_products_2d(src: &[f32], h: usize, w: usize, radius: usize, kw: f32) -> Vec<f32> {
    if h == 0 || w == 0 {
        return src.to_vec();
    }
    let prod: Vec<f64> = src.iter().map(|&v| (v * kw) as f64).collect();
    let r = radius as isize;
    let mut tmp = vec![0.0f64; h * w];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let roff = y * w;
        for x in 0..w {
            let mut acc = 0.0f64;
            if x == 0 {
                for k in -r..=r {
                    acc += prod[roff + reflect_idx(k, w)];
                }
            } else {
                acc = row[x - 1] + prod[roff + reflect_idx(x as isize + r, w)]
                    - prod[roff + reflect_idx(x as isize - 1 - r, w)];
            }
            row[x] = acc;
        }
    });
    let mut out = vec![0.0f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = 0.0f64;
            for k in -r..=r {
                acc += tmp[reflect_idx(y as isize + k, h) * w + x];
            }
            row[x] = acc as f32;
        }
    });
    out
}

/// Separable 32-bit float Gaussian blur on HWC buffer.
fn gaussian_blur_hwc(src: &[f32], h: usize, w: usize, c: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.15 {
        return src.to_vec();
    }
    let rad = (sigma * 3.0).ceil().max(1.0) as usize;
    let klen = rad * 2 + 1;
    let mut kern = vec![0.0f32; klen];
    let mut ksum = 0.0f32;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for i in 0..klen {
        let d = (i as isize - rad as isize) as f32;
        let v = (-d * d * inv_2s2).exp();
        kern[i] = v;
        ksum += v;
    }
    for v in &mut kern {
        *v /= ksum;
    }

    let mut tmp = vec![0.0f32; h * w * c];
    tmp.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        let roff = y * w * c;
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for ki in 0..klen {
                let sx = reflect_idx(x as isize + ki as isize - rad as isize, w);
                let kw = kern[ki];
                let idx = roff + sx * c;
                for ch in 0..c {
                    acc[ch] += src[idx + ch] * kw;
                }
            }
            let out_idx = x * c;
            for ch in 0..c {
                row[out_idx + ch] = acc[ch];
            }
        }
    });

    let mut out = vec![0.0f32; h * w * c];
    out.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for ki in 0..klen {
                let sy = reflect_idx(y as isize + ki as isize - rad as isize, h);
                let kw = kern[ki];
                let idx = (sy * w + x) * c;
                for ch in 0..c {
                    acc[ch] += tmp[idx + ch] * kw;
                }
            }
            let out_idx = x * c;
            for ch in 0..c {
                row[out_idx + ch] = acc[ch];
            }
        }
    });
    out
}

/// Exact 1D Felzenszwalb-Huttenlocher squared Euclidean distance transform.
fn edt_1d(f: &[f32], out: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32) - (f[vk] + (vk * vk) as f32))
                / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let d = q as f32 - v[k] as f32;
        out[q] = d * d + f[v[k]];
    }
}

fn edt_2d_plane(inside: &[bool], h: usize, w: usize) -> Vec<f32> {
    const INF: f32 = 1.0e15;
    let mut col_out = vec![0.0f32; h * w];
    let mut col_in = vec![0.0f32; h];
    let mut c_res = vec![0.0f32; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = if inside[y * w + x] { INF } else { 0.0 };
        }
        edt_1d(&col_in, &mut c_res);
        for y in 0..h {
            col_out[y * w + x] = c_res[y];
        }
    }
    let mut final_d = vec![0.0f32; h * w];
    let mut row_o = vec![0.0f32; w];
    for y in 0..h {
        edt_1d(&col_out[y * w..(y + 1) * w], &mut row_o);
        for x in 0..w {
            final_d[y * w + x] = row_o[x].max(0.0).sqrt();
        }
    }
    final_d
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn rand_normal(seed: u64, idx: usize) -> f32 {
    let h1 = splitmix64(seed ^ ((idx as u64).wrapping_mul(0x9e3779b185ebca87)));
    let h2 = splitmix64(h1);
    let u1 = (((h1 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
    let u2 = ((h2 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Python-Exposed High-Throughput Batch Functions for MaskOps / MaskRefine
// ─────────────────────────────────────────────────────────────────────────────

/// O(1)-per-pixel parallel Rust morphological op across video batch [B, H, W].
/// mode: "dilate" | "erode" | "open" | "close"
#[pyfunction]
fn morph_batch_rs<'py>(
    py: Python<'py>,
    masks: PyReadonlyArray3<'py, f32>,
    radius: usize,
    mode: &str,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = masks.shape();
    let (b, h, w) = (sh[0], sh[1], sh[2]);
    let src = masks.as_slice()?;
    let mode_s = mode.to_lowercase();
    let plane_sz = h * w;

    let out = py.allow_threads(|| {
        let mut res = vec![0.0f32; b * plane_sz];
        res.par_chunks_mut(plane_sz).enumerate().for_each(|(i, dst)| {
            let pl = &src[i * plane_sz..(i + 1) * plane_sz];
            let r = match mode_s.as_str() {
                "dilate" | "max" => morph_2d_plane(pl, h, w, radius, true),
                // L9.607 X12: the Python reference (utils._morph_pool) erodes as 1 - maxpool(1 - x); the same float
                // steps here give the same bits (a plain min differs by 1 ulp after the two subtractions).
                "erode" | "min" => {
                    let inv: Vec<f32> = pl.iter().map(|&v| 1.0f32 - v).collect();
                    morph_2d_plane(&inv, h, w, radius, true).into_iter().map(|v| 1.0f32 - v).collect()
                }
                "open" => {
                    let e = morph_2d_plane(pl, h, w, radius, false);
                    morph_2d_plane(&e, h, w, radius, true)
                }
                "close" => {
                    let d = morph_2d_plane(pl, h, w, radius, true);
                    morph_2d_plane(&d, h, w, radius, false)
                }
                _ => pl.to_vec(),
            };
            // L9.607 X12: no clamp - the Python reference returns the pooled values as they are (its callers clamp).
            dst.copy_from_slice(&r);
        });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((b, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Fused O(1) parallel Rust trimap generator across [B, H, W] (0=bg, 0.5=unknown, 1=fg).
#[pyfunction]
fn trimap_batch_rs<'py>(
    py: Python<'py>,
    masks: PyReadonlyArray3<'py, f32>,
    erode_r: usize,
    dilate_r: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = masks.shape();
    let (b, h, w) = (sh[0], sh[1], sh[2]);
    let src = masks.as_slice()?;
    let plane_sz = h * w;

    let out = py.allow_threads(|| {
        let mut res = vec![0.0f32; b * plane_sz];
        res.par_chunks_mut(plane_sz).enumerate().for_each(|(i, dst)| {
            let pl = &src[i * plane_sz..(i + 1) * plane_sz];
            let bin: Vec<f32> = pl.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect();
            let fg = morph_2d_plane(&bin, h, w, erode_r, false);
            let outer = morph_2d_plane(&bin, h, w, dilate_r, true);
            for idx in 0..plane_sz {
                let m = pl[idx];
                let is_soft = m > 0.01 && m < 0.99;
                let mut f_v = fg[idx];
                let mut u_v = (outer[idx] - f_v).clamp(0.0, 1.0);
                if is_soft {
                    f_v = 0.0;
                    u_v = 1.0;
                }
                dst[idx] = (f_v + u_v * 0.5).clamp(0.0, 1.0);
            }
        });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((b, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// O(1) He et al. Guided Filter across video batch: imgs [B, H, W, 3], masks [B, H, W].
#[pyfunction]
fn guided_filter_batch_rs<'py>(
    py: Python<'py>,
    imgs: PyReadonlyArray4<'py, f32>,
    masks: PyReadonlyArray3<'py, f32>,
    radius: usize,
    eps: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let ish = imgs.shape();
    let msh = masks.shape();
    let (b, h, w) = (msh[0], msh[1], msh[2]);
    if ish[0] != b || ish[1] != h || ish[2] != w || ish[3] < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "imgs [B,H,W,3+] and masks [B,H,W] shape mismatch",
        ));
    }
    let ic = ish[3];
    let isrc = imgs.as_slice()?;
    let msrc = masks.as_slice()?;
    let plane_sz = h * w;
    let img_sz = plane_sz * ic;

    let out = py.allow_threads(|| {
        let mut res = vec![0.0f32; b * plane_sz];
        res.par_chunks_mut(plane_sz).enumerate().for_each(|(i, dst)| {
            let im = &isrc[i * img_sz..(i + 1) * img_sz];
            let p = &msrc[i * plane_sz..(i + 1) * plane_sz];
            // L9.607 X12: same float steps as refine_node._guided_filter_torch (luma weights rounded like torch's
            // python-float scalars, box = sum of x * (1/k^2) products), and no variance / output clamp (Python has
            // neither; every caller clamps afterwards).
            let (c_r, c_g, c_b) = (0.2126f64 as f32, 0.7152f64 as f32, 0.0722f64 as f32);
            let kk = (2 * radius + 1) * (2 * radius + 1);
            let kw = 1.0f32 / (kk as f32);
            let mut luma = vec![0.0f32; plane_sz];
            let mut luma2 = vec![0.0f32; plane_sz];
            let mut ip = vec![0.0f32; plane_sz];
            for idx in 0..plane_sz {
                let g = c_r * im[idx * ic] + c_g * im[idx * ic + 1] + c_b * im[idx * ic + 2];
                luma[idx] = g;
                luma2[idx] = g * g;
                ip[idx] = g * p[idx];
            }
            let mi = box_mean_products_2d(&luma, h, w, radius, kw);
            let mp = box_mean_products_2d(p, h, w, radius, kw);
            let ci = box_mean_products_2d(&luma2, h, w, radius, kw);
            let cip = box_mean_products_2d(&ip, h, w, radius, kw);
            let mut a_buf = vec![0.0f32; plane_sz];
            let mut b_buf = vec![0.0f32; plane_sz];
            for idx in 0..plane_sz {
                let vi = ci[idx] - mi[idx] * mi[idx];
                let cov = cip[idx] - mi[idx] * mp[idx];
                let a = cov / (vi + eps);
                a_buf[idx] = a;
                b_buf[idx] = mp[idx] - a * mi[idx];
            }
            let ma = box_mean_products_2d(&a_buf, h, w, radius, kw);
            let mb = box_mean_products_2d(&b_buf, h, w, radius, kw);
            for idx in 0..plane_sz {
                dst[idx] = ma[idx] * luma[idx] + mb[idx];
            }
        });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((b, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Parallel Rust border-flood hole fill + connected-component anti-speckle across [B, H, W].
#[pyfunction]
fn hole_fill_despeckle_batch_rs<'py>(
    py: Python<'py>,
    masks: PyReadonlyArray3<'py, f32>,
    thresh: f32,
    fill_holes: bool,
    min_blob_px: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = masks.shape();
    let (b, h, w) = (sh[0], sh[1], sh[2]);
    let src = masks.as_slice()?;
    let plane_sz = h * w;

    let out = py.allow_threads(|| {
        let mut res = vec![0.0f32; b * plane_sz];
        res.par_chunks_mut(plane_sz).enumerate().for_each(|(bi, dst)| {
            let pl = &src[bi * plane_sz..(bi + 1) * plane_sz];
            dst.copy_from_slice(pl);
            let mut bin: Vec<u8> = pl.iter().map(|&v| if v > thresh { 1 } else { 0 }).collect();

            if fill_holes && h > 2 && w > 2 {
                // BFS from border background pixels
                let mut ext = vec![0u8; plane_sz];
                let mut q: Vec<usize> = Vec::with_capacity(2 * (h + w));
                for x in 0..w {
                    let top = x;
                    let bot = (h - 1) * w + x;
                    if bin[top] == 0 && ext[top] == 0 {
                        ext[top] = 1;
                        q.push(top);
                    }
                    if bin[bot] == 0 && ext[bot] == 0 {
                        ext[bot] = 1;
                        q.push(bot);
                    }
                }
                for y in 1..h - 1 {
                    let l = y * w;
                    let r = y * w + (w - 1);
                    if bin[l] == 0 && ext[l] == 0 {
                        ext[l] = 1;
                        q.push(l);
                    }
                    if bin[r] == 0 && ext[r] == 0 {
                        ext[r] = 1;
                        q.push(r);
                    }
                }
                let mut head = 0usize;
                while head < q.len() {
                    let cur = q[head];
                    head += 1;
                    let cy = cur / w;
                    let cx = cur % w;
                    if cx > 0 {
                        let nb = cur - 1;
                        if bin[nb] == 0 && ext[nb] == 0 {
                            ext[nb] = 1;
                            q.push(nb);
                        }
                    }
                    if cx + 1 < w {
                        let nb = cur + 1;
                        if bin[nb] == 0 && ext[nb] == 0 {
                            ext[nb] = 1;
                            q.push(nb);
                        }
                    }
                    if cy > 0 {
                        let nb = cur - w;
                        if bin[nb] == 0 && ext[nb] == 0 {
                            ext[nb] = 1;
                            q.push(nb);
                        }
                    }
                    if cy + 1 < h {
                        let nb = cur + w;
                        if bin[nb] == 0 && ext[nb] == 0 {
                            ext[nb] = 1;
                            q.push(nb);
                        }
                    }
                }
                for idx in 0..plane_sz {
                    if bin[idx] == 0 && ext[idx] == 0 {
                        bin[idx] = 1;
                        dst[idx] = 1.0;
                    }
                }
            }

            if min_blob_px > 1 {
                let mut visited = vec![0u8; plane_sz];
                let mut comp: Vec<usize> = Vec::new();
                for start in 0..plane_sz {
                    if bin[start] == 0 || visited[start] != 0 {
                        continue;
                    }
                    comp.clear();
                    visited[start] = 1;
                    comp.push(start);
                    let mut head = 0usize;
                    while head < comp.len() {
                        let cur = comp[head];
                        head += 1;
                        let cy = cur / w;
                        let cx = cur % w;
                        if cx > 0 {
                            let nb = cur - 1;
                            if bin[nb] != 0 && visited[nb] == 0 {
                                visited[nb] = 1;
                                comp.push(nb);
                            }
                        }
                        if cx + 1 < w {
                            let nb = cur + 1;
                            if bin[nb] != 0 && visited[nb] == 0 {
                                visited[nb] = 1;
                                comp.push(nb);
                            }
                        }
                        if cy > 0 {
                            let nb = cur - w;
                            if bin[nb] != 0 && visited[nb] == 0 {
                                visited[nb] = 1;
                                comp.push(nb);
                            }
                        }
                        if cy + 1 < h {
                            let nb = cur + w;
                            if bin[nb] != 0 && visited[nb] == 0 {
                                visited[nb] = 1;
                                comp.push(nb);
                            }
                        }
                    }
                    if comp.len() < min_blob_px {
                        for &idx in &comp {
                            dst[idx] = 0.0;
                        }
                    }
                }
            }
            // L9.607 X12: the Python reference (refine_node._hole_fill) returns out.clip(0, 1).
            for v in dst.iter_mut() {
                *v = v.clamp(0.0, 1.0);
            }
        });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((b, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[inline]
fn sample_bilinear_1c(buf: &[f32], h: usize, w: usize, fx: f32, fy: f32) -> f32 {
    let x = fx.clamp(0.0, (w - 1) as f32);
    let y = fy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = x - x0 as f32;
    let wy = y - y0 as f32;
    let v00 = buf[y0 * w + x0];
    let v01 = buf[y0 * w + x1];
    let v10 = buf[y1 * w + x0];
    let v11 = buf[y1 * w + x1];
    (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy
}

#[inline]
fn sample_bilinear_rgb(buf: &[f32], h: usize, w: usize, c: usize, fx: f32, fy: f32) -> [f32; 3] {
    let x = fx.clamp(0.0, (w - 1) as f32);
    let y = fy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = x - x0 as f32;
    let wy = y - y0 as f32;
    let i00 = (y0 * w + x0) * c;
    let i01 = (y0 * w + x1) * c;
    let i10 = (y1 * w + x0) * c;
    let i11 = (y1 * w + x1) * c;
    let w00 = (1.0 - wx) * (1.0 - wy);
    let w01 = wx * (1.0 - wy);
    let w10 = (1.0 - wx) * wy;
    let w11 = wx * wy;
    [
        buf[i00] * w00 + buf[i01] * w01 + buf[i10] * w10 + buf[i11] * w11,
        buf[i00 + 1] * w00 + buf[i01 + 1] * w01 + buf[i10 + 1] * w10 + buf[i11 + 1] * w11,
        buf[i00 + 2] * w00 + buf[i01 + 2] * w01 + buf[i10 + 2] * w10 + buf[i11 + 2] * w11,
    ]
}

#[inline]
fn median3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b.min(c)).min(b.max(c))
}

/// Fused zero-copy parallel Rust bidirectional optical-flow 3-frame median temporal stabiliser.
/// Takes low-res DIS flows [B-2, fh, fw, 2] (cur->prev and cur->next) and fuses upsampling +
/// bilinear warp + photometric trust + unknown-band 3-frame median in ONE Rayon pass across frames!
#[pyfunction]
fn bidir_flow_median_fuse_rs<'py>(
    py: Python<'py>,
    imgs: PyReadonlyArray4<'py, f32>,
    alphas: PyReadonlyArray3<'py, f32>,
    trimaps: PyReadonlyArray3<'py, f32>,
    flow_prev: PyReadonlyArray4<'py, f32>,
    flow_next: PyReadonlyArray4<'py, f32>,
    strength: f32,
    photo_tol: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let ash = alphas.shape();
    let ish = imgs.shape();
    let fsh = flow_prev.shape();
    let (b, h, w) = (ash[0], ash[1], ash[2]);
    let ic = ish[3];
    let (fh, fw) = (fsh[1], fsh[2]);
    let isrc = imgs.as_slice()?;
    let asrc = alphas.as_slice()?;
    let tsrc = trimaps.as_slice()?;
    let fp_src = flow_prev.as_slice()?;
    let fn_src = flow_next.as_slice()?;

    let plane_sz = h * w;
    let img_sz = plane_sz * ic;
    let f_sz = fh * fw * 2;
    let sx_f = w as f32 / fw as f32;
    let sy_f = h as f32 / fh as f32;
    let inv_sx = (fw as f32) / (w as f32);
    let inv_sy = (fh as f32) / (h as f32);
    let inv_tol = 1.0 / photo_tol.max(1e-4);
    let s = strength.clamp(0.0, 1.0);

    let out = py.allow_threads(|| {
        let mut res = asrc.to_vec();
        if b < 3 || s <= 0.0 {
            return res;
        }
        res[plane_sz..(b - 1) * plane_sz]
            .par_chunks_mut(plane_sz)
            .enumerate()
            .for_each(|(k, dst)| {
                let i = k + 1;
                let a_prev = &asrc[(i - 1) * plane_sz..i * plane_sz];
                let a_cur = &asrc[i * plane_sz..(i + 1) * plane_sz];
                let a_next = &asrc[(i + 1) * plane_sz..(i + 2) * plane_sz];
                let i_prev = &isrc[(i - 1) * img_sz..i * img_sz];
                let i_cur = &isrc[i * img_sz..(i + 1) * img_sz];
                let i_next = &isrc[(i + 1) * img_sz..(i + 2) * img_sz];
                let tri = &tsrc[i * plane_sz..(i + 1) * plane_sz];
                let fp = &fp_src[k * f_sz..(k + 1) * f_sz];
                let fn_ = &fn_src[k * f_sz..(k + 1) * f_sz];

                for y in 0..h {
                    let ffy = ((y as f32 + 0.5) * inv_sy - 0.5).clamp(0.0, (fh - 1) as f32);
                    let fy0 = ffy.floor() as usize;
                    let fy1 = (fy0 + 1).min(fh - 1);
                    let fwy = ffy - fy0 as f32;
                    for x in 0..w {
                        let idx = y * w + x;
                        let tv = tri[idx];
                        if tv <= 0.01 || tv >= 0.99 {
                            dst[idx] = a_cur[idx];
                            continue;
                        }
                        let ffx = ((x as f32 + 0.5) * inv_sx - 0.5).clamp(0.0, (fw - 1) as f32);
                        let fx0 = ffx.floor() as usize;
                        let fx1 = (fx0 + 1).min(fw - 1);
                        let fwx = ffx - fx0 as f32;

                        let w00 = (1.0 - fwx) * (1.0 - fwy);
                        let w01 = fwx * (1.0 - fwy);
                        let w10 = (1.0 - fwx) * fwy;
                        let w11 = fwx * fwy;
                        let j00 = (fy0 * fw + fx0) * 2;
                        let j01 = (fy0 * fw + fx1) * 2;
                        let j10 = (fy1 * fw + fx0) * 2;
                        let j11 = (fy1 * fw + fx1) * 2;

                        let px_dx = (fp[j00] * w00 + fp[j01] * w01 + fp[j10] * w10 + fp[j11] * w11) * sx_f;
                        let px_dy = (fp[j00 + 1] * w00 + fp[j01 + 1] * w01 + fp[j10 + 1] * w10 + fp[j11 + 1] * w11) * sy_f;
                        let nx_dx = (fn_[j00] * w00 + fn_[j01] * w01 + fn_[j10] * w10 + fn_[j11] * w11) * sx_f;
                        let nx_dy = (fn_[j00 + 1] * w00 + fn_[j01 + 1] * w01 + fn_[j10 + 1] * w10 + fn_[j11 + 1] * w11) * sy_f;

                        let mx_p = x as f32 + px_dx;
                        let my_p = y as f32 + px_dy;
                        let mx_n = x as f32 + nx_dx;
                        let my_n = y as f32 + nx_dy;

                        let wa_p = sample_bilinear_1c(a_prev, h, w, mx_p, my_p);
                        let wa_n = sample_bilinear_1c(a_next, h, w, mx_n, my_n);
                        let wi_p = sample_bilinear_rgb(i_prev, h, w, ic, mx_p, my_p);
                        let wi_n = sample_bilinear_rgb(i_next, h, w, ic, mx_n, my_n);
                        let ci = idx * ic;
                        let err_p = ((wi_p[0] - i_cur[ci]).abs()
                            + (wi_p[1] - i_cur[ci + 1]).abs()
                            + (wi_p[2] - i_cur[ci + 2]).abs())
                            * (1.0 / 3.0);
                        let err_n = ((wi_n[0] - i_cur[ci]).abs()
                            + (wi_n[1] - i_cur[ci + 1]).abs()
                            + (wi_n[2] - i_cur[ci + 2]).abs())
                            * (1.0 / 3.0);
                        let tp = (1.0 - err_p * inv_tol).clamp(0.0, 1.0);
                        let tn = (1.0 - err_n * inv_tol).clamp(0.0, 1.0);
                        let ac = a_cur[idx];
                        let vp = ac + tp * (wa_p - ac);
                        let vn = ac + tn * (wa_n - ac);
                        let med = median3(vp, ac, vn);
                        let w_blend = s * tp.max(tn);
                        dst[idx] = (ac * (1.0 - w_blend) + med * w_blend).clamp(0.0, 1.0);
                    }
                }
            });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((b, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Strictly inward EDT feather across video batch [B, H, W] in parallel Rust.
#[pyfunction]
fn inward_edt_feather_batch_rs<'py>(
    py: Python<'py>,
    masks: PyReadonlyArray3<'py, f32>,
    feather_px: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = masks.shape();
    let (b, h, w) = (sh[0], sh[1], sh[2]);
    let src = masks.as_slice()?;
    let plane_sz = h * w;
    let f = feather_px.max(1) as f32;

    let out = py.allow_threads(|| {
        let mut res = vec![0.0f32; b * plane_sz];
        res.par_chunks_mut(plane_sz).enumerate().for_each(|(bi, dst)| {
            let pl = &src[bi * plane_sz..(bi + 1) * plane_sz];
            let inside: Vec<bool> = pl.iter().map(|&v| v > 0.5).collect();
            let d = edt_2d_plane(&inside, h, w);
            for i in 0..plane_sz {
                if inside[i] {
                    let t = (d[i] / f).clamp(0.0, 1.0);
                    dst[i] = t * t * (3.0 - 2.0 * t);
                } else {
                    dst[i] = 0.0;
                }
            }
        });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((b, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. 2D VFX Prep Kernels: Click Clean-Plate Pro & Beauty Skin Soften/Blend Pro
// ─────────────────────────────────────────────────────────────────────────────

/// 32-bit float Click Clean-Plate Pro (Nearest Clean Pixel Voronoi Pull + Multi-Scale
/// Harmonic Diffusion + Nearby Clean Patch Texture Synthesis + Outer-Ring Grain Restore).
/// Guarantees 0.00000000 pixel diff outside mask <= 0.5!
#[pyfunction]
#[pyo3(signature = (img, mask, smooth_iters=24, texture_strength=0.65, grain_strength=0.85, seed=1009, preserve_hdr=false))]
fn clean_plate_fill_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f32>,
    mask: PyReadonlyArray2<'py, f32>,
    smooth_iters: usize,
    texture_strength: f32,
    grain_strength: f32,
    seed: u64,
    preserve_hdr: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = img.shape();
    let (h, w) = (sh[0], sh[1]);
    let src = img.as_slice()?;
    let msrc = mask.as_slice()?;
    let n = h * w;

    // L9.607 X13: preserve_hdr=false keeps the [0, 1] clamp (old behaviour, bit-identical); true clamps only the
    // lower bound so HDR values above 1.0 survive inside the cleaned area.
    let clip = move |v: f32| -> f32 { if preserve_hdr { v.max(0.0) } else { v.clamp(0.0, 1.0) } };
    let out = py.allow_threads(|| {
        let hole: Vec<bool> = msrc.iter().map(|&v| v > 0.5).collect();
        if !hole.iter().any(|&v| v) {
            return src.to_vec();
        }

        // Step 1: Jump-Flooding / Multi-source BFS nearest clean pixel Voronoi pull!
        // Every masked pixel immediately retrieves the coordinates of its exact nearest clean pixel.
        let mut near_x = vec![-1i32; n];
        let mut near_y = vec![-1i32; n];
        let mut dist = vec![i32::MAX; n];
        let mut q: Vec<usize> = Vec::with_capacity(n / 4 + 64);

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if !hole[idx] {
                    near_x[idx] = x as i32;
                    near_y[idx] = y as i32;
                    dist[idx] = 0;
                    // Push boundary clean pixels adjacent to hole
                    let adj_hole = (x > 0 && hole[idx - 1])
                        || (x + 1 < w && hole[idx + 1])
                        || (y > 0 && hole[idx - w])
                        || (y + 1 < h && hole[idx + w]);
                    if adj_hole {
                        q.push(idx);
                    }
                }
            }
        }
        let mut head = 0usize;
        let dirs: [(isize, isize); 8] = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (1, -1), (-1, 1), (1, 1),
        ];
        while head < q.len() {
            let cur = q[head];
            head += 1;
            let cy = (cur / w) as isize;
            let cx = (cur % w) as isize;
            let sx = near_x[cur];
            let sy = near_y[cur];
            for &(dx, dy) in &dirs {
                let nx = cx + dx;
                let ny = cy + dy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let nidx = (ny as usize) * w + (nx as usize);
                if !hole[nidx] {
                    continue;
                }
                let ddx = nx as i32 - sx;
                let ddy = ny as i32 - sy;
                let nd = ddx * ddx + ddy * ddy;
                if nd < dist[nidx] {
                    dist[nidx] = nd;
                    near_x[nidx] = sx;
                    near_y[nidx] = sy;
                    q.push(nidx);
                }
            }
        }

        // Initialize filled image with nearest clean pixels (reflect-mirrored across boundary for natural texture!)
        let mut fill = src.to_vec();
        let mut tex_src = src.to_vec();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if !hole[idx] {
                    continue;
                }
                let bx = near_x[idx].clamp(0, (w - 1) as i32);
                let by = near_y[idx].clamp(0, (h - 1) as i32);
                // Base color from exact nearest clean pixel
                let bidx = ((by as usize) * w + (bx as usize)) * 3;
                fill[idx * 3] = src[bidx];
                fill[idx * 3 + 1] = src[bidx + 1];
                fill[idx * 3 + 2] = src[bidx + 2];

                // Mirror reflection across the boundary to pull real surrounding clean texture (skin pores/fabric/ground)!
                let rx = (2 * bx - x as i32).clamp(0, (w - 1) as i32) as usize;
                let ry = (2 * by - y as i32).clamp(0, (h - 1) as i32) as usize;
                let ridx = ry * w + rx;
                let tidx = if !hole[ridx] { ridx * 3 } else { bidx };
                tex_src[idx * 3] = src[tidx];
                tex_src[idx * 3 + 1] = src[tidx + 1];
                tex_src[idx * 3 + 2] = src[tidx + 2];
            }
        }

        // Step 2: Fast parallel Jacobi harmonic diffusion strictly inside hole for smooth shading/gradient
        let mut cur_buf = fill.clone();
        let mut nxt_buf = fill.clone();
        let iters = smooth_iters.clamp(4, 128);
        for _ in 0..iters {
            nxt_buf.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let idx = y * w + x;
                    if !hole[idx] {
                        let o = idx * 3;
                        row[x * 3] = src[o];
                        row[x * 3 + 1] = src[o + 1];
                        row[x * 3 + 2] = src[o + 2];
                        continue;
                    }
                    let xl = x.saturating_sub(1);
                    let xr = (x + 1).min(w - 1);
                    let yu = y.saturating_sub(1);
                    let yd = (y + 1).min(h - 1);
                    let i_l = (y * w + xl) * 3;
                    let i_r = (y * w + xr) * 3;
                    let i_u = (yu * w + x) * 3;
                    let i_d = (yd * w + x) * 3;
                    for c in 0..3 {
                        row[x * 3 + c] = 0.25 * (cur_buf[i_l + c] + cur_buf[i_r + c] + cur_buf[i_u + c] + cur_buf[i_d + c]);
                    }
                }
            });
            std::mem::swap(&mut cur_buf, &mut nxt_buf);
        }

        // Step 3: Extract high-frequency clean texture from reflected clean surround and inject into smooth harmonic base!
        let tex_s = texture_strength.clamp(0.0, 1.0);
        if tex_s > 1e-4 {
            let tex_low = gaussian_blur_hwc(&tex_src, h, w, 3, 4.0);
            cur_buf.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
                if hole[i] {
                    for c in 0..3 {
                        let hf = tex_src[i * 3 + c] - tex_low[i * 3 + c];
                        px[c] = clip(px[c] + hf * tex_s);
                    }
                }
            });
        }

        // Step 4: Outer-ring cinema sensor grain calibration & restoration
        if grain_strength > 1e-4 {
            let orig_blur = gaussian_blur_hwc(src, h, w, 3, 1.5);
            let mut sum2 = [0.0f64; 3];
            let mut cnt = 0usize;
            for i in 0..n {
                if !hole[i] {
                    // Check if within ~24px of hole
                    let y = i / w;
                    let x = i % w;
                    let near_h = (x > 2 && hole[i - 3])
                        || (x + 3 < w && hole[i + 3])
                        || (y > 2 && hole[i - 3 * w])
                        || (y + 3 < h && hole[i + 3 * w]);
                    if near_h {
                        for c in 0..3 {
                            let d = (src[i * 3 + c] - orig_blur[i * 3 + c]) as f64;
                            sum2[c] += d * d;
                        }
                        cnt += 1;
                    }
                }
            }
            if cnt >= 32 {
                let mut target_std = [0.0f32; 3];
                for c in 0..3 {
                    target_std[c] = ((sum2[c] / cnt as f64).sqrt() as f32 * grain_strength * 0.65).min(0.06);
                }
                cur_buf.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
                    if hole[i] {
                        let ln = rand_normal(seed, i);
                        for c in 0..3 {
                            let cn = rand_normal(seed.wrapping_add((c as u64 + 1) * 7919), i);
                            let g = (0.72 * ln + 0.28 * cn) * target_std[c];
                            px[c] = clip(px[c] + g);
                        }
                    }
                });
            }
        }

        // Step 5: Hard-lock every pixel outside mask <= 0.5 bit-identical to original plate!
        cur_buf.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
            if !hole[i] {
                px[0] = src[i * 3];
                px[1] = src[i * 3 + 1];
                px[2] = src[i * 3 + 2];
            } else {
                px[0] = clip(px[0]);
                px[1] = clip(px[1]);
                px[2] = clip(px[2]);
            }
        });
        cur_buf
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// 32-bit float 2D Beauty Skin Soften & Nearby-Pixel Surface Blend Pro (parallel Rust).
/// Preserves real skin pores via frequency separation + edge-preserving bilateral low-frequency smoothing
/// + optional nearby-pixel clean surface blending + strictly inward EDT zero-bleed masking!
#[pyfunction]
#[pyo3(signature = (img, mask, freq_sigma=3.5, smooth_radius=9, range_sigma=0.08, pore_preserve=0.82, nearby_blend=0.25, inward_feather_px=12, preserve_hdr=false))]
fn beauty_skin_soften_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f32>,
    mask: PyReadonlyArray2<'py, f32>,
    freq_sigma: f32,
    smooth_radius: usize,
    range_sigma: f32,
    pore_preserve: f32,
    nearby_blend: f32,
    inward_feather_px: usize,
    preserve_hdr: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = img.shape();
    let (h, w) = (sh[0], sh[1]);
    let src = img.as_slice()?;
    let msrc = mask.as_slice()?;
    let n = h * w;

    let out = py.allow_threads(|| {
        let inside: Vec<bool> = msrc.iter().map(|&v| v > 0.5).collect();
        if !inside.iter().any(|&v| v) {
            return src.to_vec();
        }
        // Strictly inward EDT feather so outside mask stays 100% bit-exact
        let dist = edt_2d_plane(&inside, h, w);
        let f_px = inward_feather_px.max(1) as f32;
        let alpha: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                if inside[i] {
                    let t = (dist[i] / f_px).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else {
                    0.0
                }
            })
            .collect();

        // 1. Frequency Separation: low = smooth lighting/color, high = real skin pores/grain
        let low = gaussian_blur_hwc(src, h, w, 3, freq_sigma.max(0.8));

        // 2. Edge-preserving Bilateral Filter on Low-Frequency layer (strictly inside active mask pixels!)
        let rad = smooth_radius.clamp(2, 24) as isize;
        let inv_2sig_s = 1.0 / (2.0 * (rad as f32 * 0.55).powi(2));
        let inv_2sig_r = 1.0 / (2.0 * range_sigma.max(0.01).powi(2));
        let stride = if rad > 10 { 2isize } else { 1isize };

        let mut low_smooth = low.clone();
        low_smooth.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let idx = y * w + x;
                if alpha[idx] < 1e-4 {
                    continue;
                }
                let ci = idx * 3;
                let r0 = low[ci];
                let g0 = low[ci + 1];
                let b0 = low[ci + 2];
                let mut acc = [0.0f32; 3];
                let mut wsum = 0.0f32;
                let mut dy = -rad;
                while dy <= rad {
                    let sy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                    let dy2 = (dy * dy) as f32;
                    let mut dx = -rad;
                    while dx <= rad {
                        let sx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                        let ni = (sy * w + sx) * 3;
                        let dr = low[ni] - r0;
                        let dg = low[ni + 1] - g0;
                        let db = low[ni + 2] - b0;
                        let d2_c = dr * dr + dg * dg + db * db;
                        let d2_s = dy2 + (dx * dx) as f32;
                        let wt = (-d2_s * inv_2sig_s - d2_c * inv_2sig_r).exp();
                        acc[0] += low[ni] * wt;
                        acc[1] += low[ni + 1] * wt;
                        acc[2] += low[ni + 2] * wt;
                        wsum += wt;
                        dx += stride;
                    }
                    dy += stride;
                }
                let inv_w = 1.0 / wsum.max(1e-6);
                row[x * 3] = acc[0] * inv_w;
                row[x * 3 + 1] = acc[1] * inv_w;
                row[x * 3 + 2] = acc[2] * inv_w;
            }
        });

        // 3. Optional Nearby-Pixel Clean Surface Blend (averages broader clean skin/surface tone into blemishes/seams)
        let nb_s = nearby_blend.clamp(0.0, 1.0);
        let broad = if nb_s > 1e-4 {
            gaussian_blur_hwc(&low_smooth, h, w, 3, (freq_sigma * 3.0).clamp(4.0, 28.0))
        } else {
            Vec::new()
        };

        // 4. Recombine: smoothed_low (+ nearby blend) + preserved high-frequency pores, hard-locked outside mask!
        let pp = pore_preserve.clamp(0.0, 1.5);
        let mut res = src.to_vec();
        res.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
            let a = alpha[i];
            if a < 1e-4 {
                return;
            }
            let o = i * 3;
            for c in 0..3 {
                let hi = src[o + c] - low[o + c];
                let mut base = low_smooth[o + c];
                if nb_s > 1e-4 {
                    base = base * (1.0 - nb_s * 0.55) + broad[o + c] * (nb_s * 0.55);
                }
                // L9.607 X13: preserve_hdr clamps only the lower bound (a 1.8 highlight stays 1.8).
                let beautified = if preserve_hdr { (base + hi * pp).max(0.0) } else { (base + hi * pp).clamp(0.0, 1.0) };
                px[c] = src[o + c] * (1.0 - a) + beautified * a;
            }
        });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Parallel Rust 32-bit float Luma-Preserving Despill + Exact Voronoi Nuke EdgeExtend across [B, H, W, 3].
/// despill_mode: 0=off, 1=green_screen, 2=blue_screen, 3=red_spill
#[pyfunction]
#[pyo3(signature = (imgs, alphas, despill_mode=1, despill_strength=0.85, luma_preserve=0.75, extend_px=6, core_thresh=0.85))]
fn edge_despill_extend_batch_rs<'py>(
    py: Python<'py>,
    imgs: PyReadonlyArray4<'py, f32>,
    alphas: PyReadonlyArray3<'py, f32>,
    despill_mode: i32,
    despill_strength: f32,
    luma_preserve: f32,
    extend_px: usize,
    core_thresh: f32,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let ish = imgs.shape();
    let (b, h, w, c) = (ish[0], ish[1], ish[2], ish[3]);
    let isrc = imgs.as_slice()?;
    let asrc = alphas.as_slice()?;
    let plane_sz = h * w;
    let img_sz = plane_sz * c;
    let ds = despill_strength.clamp(0.0, 1.0);
    let lp = luma_preserve.clamp(0.0, 1.0);
    let ct = core_thresh.clamp(0.05, 0.99);
    let max_d2 = (extend_px * extend_px) as i32;

    let out = py.allow_threads(|| {
        let mut res = vec![0.0f32; b * plane_sz * 3];
        res.par_chunks_mut(plane_sz * 3).enumerate().for_each(|(bi, dst)| {
            let im = &isrc[bi * img_sz..(bi + 1) * img_sz];
            let al = &asrc[bi * plane_sz..(bi + 1) * plane_sz];

            // 1. Luma-preserving color despill
            for i in 0..plane_sz {
                let mut r = im[i * c];
                let mut g = im[i * c + 1];
                let mut bl = im[i * c + 2];
                if despill_mode > 0 && ds > 1e-4 {
                    let lum0 = 0.2126 * r + 0.7152 * g + 0.0722 * bl;
                    if despill_mode == 1 {
                        let lim = 0.5 * (r + bl);
                        g -= (g - lim).max(0.0) * ds;
                    } else if despill_mode == 2 {
                        let lim = 0.5 * (r + g);
                        bl -= (bl - lim).max(0.0) * ds;
                    } else {
                        let lim = 0.5 * (g + bl);
                        r -= (r - lim).max(0.0) * ds;
                    }
                    if lp > 1e-4 {
                        let lum1 = 0.2126 * r + 0.7152 * g + 0.0722 * bl;
                        let dl = (lum0 - lum1) * lp;
                        r = (r + dl).max(0.0);
                        g = (g + dl).max(0.0);
                        bl = (bl + dl).max(0.0);
                    }
                }
                dst[i * 3] = r;
                dst[i * 3 + 1] = g;
                dst[i * 3 + 2] = bl;
            }

            // 2. Exact Voronoi Nuke EdgeExtend from solid core (alpha >= core_thresh) into fringe
            if extend_px > 0 {
                let mut near_x = vec![-1i32; plane_sz];
                let mut near_y = vec![-1i32; plane_sz];
                let mut dist2 = vec![i32::MAX; plane_sz];
                let mut q: Vec<usize> = Vec::with_capacity(plane_sz / 8 + 64);

                for y in 0..h {
                    for x in 0..w {
                        let idx = y * w + x;
                        if al[idx] >= ct {
                            near_x[idx] = x as i32;
                            near_y[idx] = y as i32;
                            dist2[idx] = 0;
                            let adj_fringe = (x > 0 && al[idx - 1] < ct)
                                || (x + 1 < w && al[idx + 1] < ct)
                                || (y > 0 && al[idx - w] < ct)
                                || (y + 1 < h && al[idx + w] < ct);
                            if adj_fringe {
                                q.push(idx);
                            }
                        }
                    }
                }
                let dirs: [(isize, isize); 8] = [
                    (-1, 0), (1, 0), (0, -1), (0, 1),
                    (-1, -1), (1, -1), (-1, 1), (1, 1),
                ];
                let mut head = 0usize;
                while head < q.len() {
                    let cur = q[head];
                    head += 1;
                    let cy = (cur / w) as isize;
                    let cx = (cur % w) as isize;
                    let sx = near_x[cur];
                    let sy = near_y[cur];
                    for &(dx, dy) in &dirs {
                        let nx = cx + dx;
                        let ny = cy + dy;
                        if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                            continue;
                        }
                        let nidx = (ny as usize) * w + (nx as usize);
                        if al[nidx] >= ct {
                            continue;
                        }
                        let ddx = nx as i32 - sx;
                        let ddy = ny as i32 - sy;
                        let nd = ddx * ddx + ddy * ddy;
                        if nd <= max_d2 && nd < dist2[nidx] {
                            dist2[nidx] = nd;
                            near_x[nidx] = sx;
                            near_y[nidx] = sy;
                            q.push(nidx);
                        }
                    }
                }

                let base = dst.to_vec();
                for i in 0..plane_sz {
                    let a = al[i];
                    if a > 1e-4 && a < ct && near_x[i] >= 0 {
                        let sidx = ((near_y[i] as usize) * w + (near_x[i] as usize)) * 3;
                        let blend = (1.0 - (a / ct)).clamp(0.0, 1.0);
                        for ch in 0..3 {
                            dst[i * 3 + ch] = base[i * 3 + ch] * (1.0 - blend) + base[sidx + ch] * blend;
                        }
                    }
                }
            }
        });
        res
    });
    let arr = numpy::ndarray::Array4::from_shape_vec((b, h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Fused parallel Rust QC metrics across video batch [B, H, W]:
/// returns (area_per_frame, iou_to_prev, edge_detail_ratio).
#[pyfunction]
fn qc_edge_metrics_batch_rs<'py>(
    py: Python<'py>,
    alphas: PyReadonlyArray3<'py, f32>,
    coarse: PyReadonlyArray3<'py, f32>,
    band_radius: usize,
) -> PyResult<(Vec<f32>, Vec<f32>, f32)> {
    let sh = alphas.shape();
    let (b, h, w) = (sh[0], sh[1], sh[2]);
    let asrc = alphas.as_slice()?;
    let csrc = coarse.as_slice()?;
    let plane_sz = h * w;
    let inv_sz = 1.0 / (plane_sz.max(1) as f32);

    let (areas, ious, detail) = py.allow_threads(|| {
        let per_frame: Vec<(f32, f64, f64)> = (0..b)
            .into_par_iter()
            .map(|bi| {
                let al = &asrc[bi * plane_sz..(bi + 1) * plane_sz];
                let co = &csrc[bi * plane_sz..(bi + 1) * plane_sz];
                let bin: Vec<f32> = co.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect();
                let dil = morph_2d_plane(&bin, h, w, band_radius, true);
                let ero = morph_2d_plane(&bin, h, w, band_radius, false);
                let mut area_cnt = 0usize;
                let mut e_a = 0.0f64;
                let mut e_c = 0.0f64;
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        if al[i] > 0.5 {
                            area_cnt += 1;
                        }
                        if (dil[i] - ero[i]) > 0.5 {
                            let ga_x = if x + 1 < w { al[i + 1] - al[i] } else { 0.0 };
                            let ga_y = if y + 1 < h { al[i + w] - al[i] } else { 0.0 };
                            let gc_x = if x + 1 < w { bin[i + 1] - bin[i] } else { 0.0 };
                            let gc_y = if y + 1 < h { bin[i + w] - bin[i] } else { 0.0 };
                            e_a += (ga_x * ga_x + ga_y * ga_y) as f64;
                            e_c += (gc_x * gc_x + gc_y * gc_y) as f64;
                        }
                    }
                }
                (area_cnt as f32 * inv_sz, e_a, e_c)
            })
            .collect();

        let areas: Vec<f32> = per_frame.iter().map(|x| x.0).collect();
        let sum_ea: f64 = per_frame.iter().map(|x| x.1).sum();
        let sum_ec: f64 = per_frame.iter().map(|x| x.2).sum();
        let detail = if sum_ec > 1e-9 { (sum_ea / sum_ec) as f32 } else { 1.0 };

        let ious: Vec<f32> = (0..b)
            .into_par_iter()
            .map(|bi| {
                if bi == 0 {
                    return 1.0f32;
                }
                let p = &asrc[(bi - 1) * plane_sz..bi * plane_sz];
                let c = &asrc[bi * plane_sz..(bi + 1) * plane_sz];
                let mut inter = 0usize;
                let mut uni = 0usize;
                for i in 0..plane_sz {
                    let a1 = p[i] > 0.5;
                    let a2 = c[i] > 0.5;
                    if a1 && a2 {
                        inter += 1;
                        uni += 1;
                    } else if a1 || a2 {
                        uni += 1;
                    }
                }
                if uni == 0 { 1.0 } else { inter as f32 / uni as f32 }
            })
            .collect();
        (areas, ious, detail)
    });
    Ok((areas, ious, detail))
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. L9.607 parity kernels: the Python reference, step for step
// ─────────────────────────────────────────────────────────────────────────────
//
// X9  bidir_flow_median_fuse_v2_rs      = _temporal_smooth.smooth_alpha_bidir_median (Python path)
// X10 edge_despill_extend_iter_batch_rs = AlphaDespillEdgeProC2C Python despill + iterative 3x3 edge extend
//
// OpenCV pieces are reproduced as the installed OpenCV computes them (measured 2026-12-21 on OpenCV 4.11.0 Windows
// and 5.1.0 Linux; a numpy emulation of each was exact on random data):
// - cv2.resize INTER_LINEAR on float: fx = (float)((dx + 0.5) * (1 / (dst / src)) - 0.5); the x index is clamped
//   with its weight forced to 0 at both ends; the y weight is NOT forced, only the row index is clipped.
// - cv2.blur 3x3 on float: BORDER_REFLECT_101, sums in double, (sum * (1.0 / 9.0)) rounded to float.
// - cv2.remap INTER_LINEAR + BORDER_REPLICATE with float maps differs between OpenCV versions:
//   variant 0 (OpenCV 4.x): map rounded to 1/32 px (cvRound, ties to even), table weights (1-ay)(1-ax) ... summed
//   left to right; variant 1 (OpenCV 5.x): exact float fraction, three fused multiply-adds (x lerp, x lerp, y lerp).
//   The caller picks the variant that reproduces its cv2.remap (remap_linear_replicate_rs probe) or stays in Python.

/// Python checks this before it routes a primitive to the native core: kernels older than 2 do not match the
/// Python reference (clamps, other algorithms), so the Python path is used with them.
pub const PARITY_VERSION: i32 = 2;

#[inline]
fn clip_idx(i: i64, n: usize) -> usize {
    if i < 0 {
        0
    } else if i as usize >= n {
        n - 1
    } else {
        i as usize
    }
}

/// One bilinear BORDER_REPLICATE sample of a [H, W, C] float buffer at (mx, my), written to out[0..c].
#[inline]
#[allow(clippy::too_many_arguments)]
fn cv_remap_px(src: &[f32], h: usize, w: usize, c: usize, mx: f32, my: f32, variant: u8, out: &mut [f32]) {
    if variant == 0 {
        let xq = (mx * 32.0f32).round_ties_even() as i32;
        let yq = (my * 32.0f32).round_ties_even() as i32;
        let sx = (xq >> 5).clamp(i16::MIN as i32, i16::MAX as i32) as i64;
        let sy = (yq >> 5).clamp(i16::MIN as i32, i16::MAX as i32) as i64;
        let ax = ((xq & 31) as f32) * (1.0f32 / 32.0f32);
        let ay = ((yq & 31) as f32) * (1.0f32 / 32.0f32);
        let w0 = (1.0f32 - ay) * (1.0f32 - ax);
        let w1 = (1.0f32 - ay) * ax;
        let w2 = ay * (1.0f32 - ax);
        let w3 = ay * ax;
        let (x0, x1) = (clip_idx(sx, w), clip_idx(sx + 1, w));
        let (y0, y1) = (clip_idx(sy, h), clip_idx(sy + 1, h));
        let (i00, i01, i10, i11) = ((y0 * w + x0) * c, (y0 * w + x1) * c, (y1 * w + x0) * c, (y1 * w + x1) * c);
        for ch in 0..c {
            out[ch] = src[i00 + ch] * w0 + src[i01 + ch] * w1 + src[i10 + ch] * w2 + src[i11 + ch] * w3;
        }
    } else {
        let fx = mx.floor();
        let fy = my.floor();
        let bx = mx - fx;
        let by = my - fy;
        let sx = fx as i64;
        let sy = fy as i64;
        let (x0, x1) = (clip_idx(sx, w), clip_idx(sx.saturating_add(1), w));
        let (y0, y1) = (clip_idx(sy, h), clip_idx(sy.saturating_add(1), h));
        let (i00, i01, i10, i11) = ((y0 * w + x0) * c, (y0 * w + x1) * c, (y1 * w + x0) * c, (y1 * w + x1) * c);
        for ch in 0..c {
            let v00 = src[i00 + ch];
            let v01 = src[i01 + ch];
            let v10 = src[i10 + ch];
            let v11 = src[i11 + ch];
            let l0 = bx.mul_add(v01 - v00, v00);
            let l1 = bx.mul_add(v11 - v10, v10);
            out[ch] = by.mul_add(l1 - l0, l0);
        }
    }
}

/// cv2.remap(src, mx, my, INTER_LINEAR, borderMode=BORDER_REPLICATE) for a float [H, W, C] source and [Hd, Wd] maps.
#[pyfunction]
fn remap_linear_replicate_rs<'py>(
    py: Python<'py>,
    src: PyReadonlyArray3<'py, f32>,
    map_x: PyReadonlyArray2<'py, f32>,
    map_y: PyReadonlyArray2<'py, f32>,
    variant: u8,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = src.shape();
    let (h, w, c) = (sh[0], sh[1], sh[2]);
    let msh = map_x.shape();
    let (hd, wd) = (msh[0], msh[1]);
    if map_y.shape() != msh || h == 0 || w == 0 || c == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("remap: map_x/map_y shapes differ or empty source"));
    }
    let s = src.as_slice()?;
    let mx = map_x.as_slice()?;
    let my = map_y.as_slice()?;
    let out = py.allow_threads(|| {
        let mut res = vec![0.0f32; hd * wd * c];
        if wd > 0 {
            res.par_chunks_mut(wd * c).enumerate().for_each(|(y, row)| {
                for x in 0..wd {
                    let i = y * wd + x;
                    cv_remap_px(s, h, w, c, mx[i], my[i], variant, &mut row[x * c..(x + 1) * c]);
                }
            });
        }
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((hd, wd, c), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// cv2.resize INTER_LINEAR coefficient table for one axis (src n_src -> dst n_dst):
/// (i0, i1, w0, w1) per destination index. `clamp_weight` = x-axis behaviour (weight forced to 0 at the ends).
fn cv_resize_axis(n_dst: usize, n_src: usize, clamp_weight: bool) -> Vec<(usize, usize, f32, f32)> {
    let scale = 1.0f64 / (n_dst as f64 / n_src as f64);
    (0..n_dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            let mut fr = f - s;
            let mut si = s as i64;
            if clamp_weight {
                if si < 0 {
                    fr = 0.0;
                    si = 0;
                }
                if si >= n_src as i64 - 1 {
                    fr = 0.0;
                    si = n_src as i64 - 1;
                }
            }
            (clip_idx(si, n_src), clip_idx(si + 1, n_src), 1.0f32 - fr, fr)
        })
        .collect()
}

/// Motion-compensated bidirectional 3-frame median, the algorithm of the Python path of
/// _temporal_smooth.smooth_alpha_bidir_median (L9.607 X9): zone = soft trimap band OR disagreement > 0.04 with either
/// warp, weight = strength * min(trust_prev, trust_next), median of the RAW warped alphas, 3x3-blurred photometric
/// error, and a frame is rewritten (and counted) only when some weight is > 0.
/// flows: [B-2, fh, fw, 2] DIS flows t -> t-1 and t -> t+1 for t = 1..B-2. With flow_resize they are resized to
/// [H, W] like cv2.resize INTER_LINEAR and scaled by (scale_x, scale_y); otherwise fh, fw must be H, W.
/// Returns (alpha [B, H, W], frames_blended).
#[pyfunction]
#[pyo3(signature = (imgs, alphas, trimaps, flow_prev, flow_next, strength, photo_tol, flow_resize, scale_x, scale_y, remap_variant))]
#[allow(clippy::too_many_arguments)]
fn bidir_flow_median_fuse_v2_rs<'py>(
    py: Python<'py>,
    imgs: PyReadonlyArray4<'py, f32>,
    alphas: PyReadonlyArray3<'py, f32>,
    trimaps: PyReadonlyArray3<'py, f32>,
    flow_prev: PyReadonlyArray4<'py, f32>,
    flow_next: PyReadonlyArray4<'py, f32>,
    strength: f32,
    photo_tol: f32,
    flow_resize: bool,
    scale_x: f32,
    scale_y: f32,
    remap_variant: u8,
) -> PyResult<(Bound<'py, PyArray3<f32>>, usize)> {
    let ash = alphas.shape().to_vec();
    let (b, h, w) = (ash[0], ash[1], ash[2]);
    let ish = imgs.shape();
    let fsh = flow_prev.shape().to_vec();
    let (fh, fw) = (fsh[1], fsh[2]);
    let bad = |m: &str| pyo3::exceptions::PyValueError::new_err(format!("bidir_flow_median_fuse_v2_rs: {m}"));
    if ish[0] != b || ish[1] != h || ish[2] != w || ish[3] != 3 {
        return Err(bad("imgs must be [B, H, W, 3] matching alphas [B, H, W]"));
    }
    if trimaps.shape() != ash.as_slice() {
        return Err(bad("trimaps must match alphas"));
    }
    if b >= 3 && (fsh[0] != b - 2 || fsh[3] != 2 || flow_next.shape() != fsh.as_slice() || fh == 0 || fw == 0) {
        return Err(bad("flows must be [B-2, fh, fw, 2] (both directions)"));
    }
    if !flow_resize && b >= 3 && (fh != h || fw != w) {
        return Err(bad("flow_resize=false needs full-size flows"));
    }
    let isrc = imgs.as_slice()?;
    let asrc = alphas.as_slice()?;
    let tsrc = trimaps.as_slice()?;
    let fp_src = flow_prev.as_slice()?;
    let fn_src = flow_next.as_slice()?;
    let plane = h * w;
    let img_sz = plane * 3;
    let f_sz = fh * fw * 2;
    let s = strength;

    let (out, blended) = py.allow_threads(|| {
        let mut res = asrc.to_vec();
        if b < 3 || !(s > 0.0) || h == 0 || w == 0 {
            return (res, 0usize);
        }
        let xco = if flow_resize { cv_resize_axis(w, fw, true) } else { Vec::new() };
        let yco = if flow_resize { cv_resize_axis(h, fh, false) } else { Vec::new() };
        let c001 = 0.01f64 as f32;
        let c099 = 0.99f64 as f32;
        let c004 = 0.04f64 as f32;
        let mut blended = 0usize;
        for i in 1..b - 1 {
            let k = i - 1;
            let a_cur = &asrc[i * plane..(i + 1) * plane];
            let i_cur = &isrc[i * img_sz..(i + 1) * img_sz];
            let tri = &tsrc[i * plane..(i + 1) * plane];
            // per row: [wa_p | wa_n | err_p | err_n], each w long
            let mut planes = vec![0.0f32; 4 * plane];
            planes.par_chunks_mut(4 * w).enumerate().for_each(|(y, row)| {
                let mut flow_row = vec![0.0f32; 2 * w];
                for dir in 0..2usize {
                    let (src_i, fl) = if dir == 0 {
                        (i - 1, &fp_src[k * f_sz..(k + 1) * f_sz])
                    } else {
                        (i + 1, &fn_src[k * f_sz..(k + 1) * f_sz])
                    };
                    if flow_resize {
                        let (y0, y1, b0, b1) = yco[y];
                        for x in 0..w {
                            let (x0, x1, a0, a1) = xco[x];
                            for ch in 0..2 {
                                let h0 = fl[(y0 * fw + x0) * 2 + ch] * a0 + fl[(y0 * fw + x1) * 2 + ch] * a1;
                                let h1 = fl[(y1 * fw + x0) * 2 + ch] * a0 + fl[(y1 * fw + x1) * 2 + ch] * a1;
                                let v = h0 * b0 + h1 * b1;
                                flow_row[x * 2 + ch] = v * if ch == 0 { scale_x } else { scale_y };
                            }
                        }
                    } else {
                        flow_row.copy_from_slice(&fl[y * w * 2..(y + 1) * w * 2]);
                    }
                    let a_src = &asrc[src_i * plane..(src_i + 1) * plane];
                    let i_src = &isrc[src_i * img_sz..(src_i + 1) * img_sz];
                    let mut wa = [0.0f32; 1];
                    let mut wi = [0.0f32; 3];
                    for x in 0..w {
                        let mx = x as f32 + flow_row[x * 2];
                        let my = y as f32 + flow_row[x * 2 + 1];
                        cv_remap_px(a_src, h, w, 1, mx, my, remap_variant, &mut wa);
                        cv_remap_px(i_src, h, w, 3, mx, my, remap_variant, &mut wi);
                        let ci = (y * w + x) * 3;
                        let e = (((wi[0] - i_cur[ci]).abs() + (wi[1] - i_cur[ci + 1]).abs())
                            + (wi[2] - i_cur[ci + 2]).abs())
                            / 3.0f32;
                        row[dir * w + x] = wa[0];
                        row[(2 + dir) * w + x] = e;
                    }
                }
            });
            // 3x3 box blur of the error (BORDER_REFLECT_101, double sums) -> trust; then the blend weight
            let mut wbuf = vec![0.0f32; plane];
            let mut med = vec![0.0f32; plane];
            wbuf.par_chunks_mut(w)
                .zip(med.par_chunks_mut(w))
                .enumerate()
                .for_each(|(y, (wrow, mrow))| {
                    let mut tr = [0.0f32; 2];
                    for x in 0..w {
                        for (dir, t) in tr.iter_mut().enumerate() {
                            let mut acc = 0.0f64;
                            for dy in -1isize..=1 {
                                let yy = reflect_idx(y as isize + dy, h);
                                for dx in -1isize..=1 {
                                    let xx = reflect_idx(x as isize + dx, w);
                                    acc += planes[yy * 4 * w + (2 + dir) * w + xx] as f64;
                                }
                            }
                            let err = (acc * (1.0f64 / 9.0f64)) as f32;
                            *t = (1.0f32 - err / photo_tol).clamp(0.0, 1.0);
                        }
                        let idx = y * w + x;
                        let ac = a_cur[idx];
                        let wa_p = planes[y * 4 * w + x];
                        let wa_n = planes[y * 4 * w + w + x];
                        mrow[x] = median3(wa_p, ac, wa_n);
                        let disagree = (wa_p - ac).abs().max((wa_n - ac).abs()) > c004;
                        let tv = tri[idx];
                        let zone = (tv > c001 && tv < c099) || disagree;
                        let trust = tr[0].min(tr[1]);
                        wrow[x] = (s * trust) * if zone { 1.0f32 } else { 0.0f32 };
                    }
                });
            if wbuf.iter().any(|&v| v > 0.0) {
                let dst = &mut res[i * plane..(i + 1) * plane];
                dst.par_iter_mut().enumerate().for_each(|(idx, d)| {
                    let wv = wbuf[idx];
                    *d = (1.0f32 - wv) * a_cur[idx] + wv * med[idx];
                });
                blended += 1;
            }
        }
        (res, blended)
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((b, h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((arr.into_pyarray(py), blended))
}

/// AlphaDespillEdgeProC2C Python path, step for step (L9.607 X10): luma-preserving despill, then `extend_iters`
/// rounds of a replicate-padded 3x3 normalised push from the solid core (alpha >= core_thresh) into the fringe; only
/// fringe pixels the push reached take the extended colour. imgs [B, H, W, 3], alphas [B, H, W] (after the choke).
/// despill_mode: 0 = off, 1 = green, 2 = blue, 3 = red (the caller passes 0 when the strength is <= 1e-4).
#[pyfunction]
#[pyo3(signature = (imgs, alphas, despill_mode, despill_strength, luma_preserve, use_luma, extend_iters, core_thresh))]
#[allow(clippy::too_many_arguments)]
fn edge_despill_extend_iter_batch_rs<'py>(
    py: Python<'py>,
    imgs: PyReadonlyArray4<'py, f32>,
    alphas: PyReadonlyArray3<'py, f32>,
    despill_mode: i32,
    despill_strength: f32,
    luma_preserve: f32,
    use_luma: bool,
    extend_iters: usize,
    core_thresh: f32,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let ish = imgs.shape();
    let (b, h, w) = (ish[0], ish[1], ish[2]);
    let ash = alphas.shape();
    if ish[3] != 3 || ash[0] != b || ash[1] != h || ash[2] != w {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "edge_despill_extend_iter_batch_rs: imgs [B,H,W,3] and alphas [B,H,W] must match",
        ));
    }
    let isrc = imgs.as_slice()?;
    let asrc = alphas.as_slice()?;
    let plane = h * w;
    let (c_r, c_g, c_b) = (0.2126f64 as f32, 0.7152f64 as f32, 0.0722f64 as f32);
    let c_1e4 = 1e-4f64 as f32;
    let c_1e5 = 1e-5f64 as f32;
    let k9 = 1.0f32 / 9.0f32;
    let ds = despill_strength;
    let lp = luma_preserve;
    let ct = core_thresh;

    let out = py.allow_threads(|| {
        let mut res = isrc.to_vec();
        if plane == 0 {
            return res;
        }
        for bi in 0..b {
            let x = &mut res[bi * plane * 3..(bi + 1) * plane * 3];
            let al = &asrc[bi * plane..(bi + 1) * plane];
            if despill_mode > 0 {
                x.par_chunks_mut(3).for_each(|px| {
                    let (r, g, bl) = (px[0], px[1], px[2]);
                    let lum0 = c_r * r + c_g * g + c_b * bl;
                    let (mut r2, mut g2, mut b2) = (r, g, bl);
                    if despill_mode == 1 {
                        let lim = 0.5f32 * (r + bl);
                        g2 = g - (g - lim).max(0.0) * ds;
                    } else if despill_mode == 2 {
                        let lim = 0.5f32 * (r + g);
                        b2 = bl - (bl - lim).max(0.0) * ds;
                    } else {
                        let lim = 0.5f32 * (g + bl);
                        r2 = r - (r - lim).max(0.0) * ds;
                    }
                    if use_luma {
                        let lum1 = c_r * r2 + c_g * g2 + c_b * b2;
                        let dl = (lum0 - lum1) * lp;
                        r2 = (r2 + dl).max(0.0);
                        g2 = (g2 + dl).max(0.0);
                        b2 = (b2 + dl).max(0.0);
                    }
                    px[0] = r2;
                    px[1] = g2;
                    px[2] = b2;
                });
            }
            if extend_iters == 0 {
                continue;
            }
            // rgb_w = x * core, w_acc = core (float 0/1)
            let mut rgb_w = vec![0.0f32; plane * 3];
            let mut w_acc = vec![0.0f32; plane];
            for i in 0..plane {
                let core = if al[i] >= ct { 1.0f32 } else { 0.0f32 };
                w_acc[i] = core;
                for ch in 0..3 {
                    rgb_w[i * 3 + ch] = x[i * 3 + ch] * core;
                }
            }
            let mut rgb_n = vec![0.0f32; plane * 3];
            let mut w_n = vec![0.0f32; plane];
            for _ in 0..extend_iters {
                rgb_n
                    .par_chunks_mut(w * 3)
                    .zip(w_n.par_chunks_mut(w))
                    .enumerate()
                    .for_each(|(y, (rrow, wrow))| {
                        for xx in 0..w {
                            let idx = y * w + xx;
                            if w_acc[idx] > 0.5 {
                                rrow[xx * 3..xx * 3 + 3].copy_from_slice(&rgb_w[idx * 3..idx * 3 + 3]);
                                wrow[xx] = w_acc[idx];
                                continue;
                            }
                            let mut acc = [0.0f32; 3];
                            let mut wb = 0.0f32;
                            for dy in -1isize..=1 {
                                let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                                for dx in -1isize..=1 {
                                    let sx = (xx as isize + dx).clamp(0, w as isize - 1) as usize;
                                    let j = sy * w + sx;
                                    for ch in 0..3 {
                                        acc[ch] += rgb_w[j * 3 + ch] * k9;
                                    }
                                    wb += w_acc[j] * k9;
                                }
                            }
                            let has_new = if wb > c_1e4 { 1.0f32 } else { 0.0f32 };
                            let den = wb.max(c_1e5);
                            for ch in 0..3 {
                                rrow[xx * 3 + ch] = (acc[ch] / den) * has_new;
                            }
                            wrow[xx] = has_new;
                        }
                    });
                std::mem::swap(&mut rgb_w, &mut rgb_n);
                std::mem::swap(&mut w_acc, &mut w_n);
            }
            x.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
                let a = al[i];
                let band = if a > c_1e4 && a < ct { 1.0f32 } else { 0.0f32 };
                let reached = if w_acc[i] > 0.5 { 1.0f32 } else { 0.0f32 };
                let eb = band * reached;
                for ch in 0..3 {
                    px[ch] = px[ch] * (1.0f32 - eb) + rgb_w[i * 3 + ch] * eb;
                }
            });
        }
        res
    });
    let arr = numpy::ndarray::Array4::from_shape_vec((b, h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pymodule]
fn c2c_rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(morph_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(trimap_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(guided_filter_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hole_fill_despeckle_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(bidir_flow_median_fuse_rs, m)?)?;
    m.add_function(wrap_pyfunction!(inward_edt_feather_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(clean_plate_fill_rs, m)?)?;
    m.add_function(wrap_pyfunction!(beauty_skin_soften_rs, m)?)?;
    m.add_function(wrap_pyfunction!(edge_despill_extend_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(qc_edge_metrics_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(remap_linear_replicate_rs, m)?)?;
    m.add_function(wrap_pyfunction!(bidir_flow_median_fuse_v2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(edge_despill_extend_iter_batch_rs, m)?)?;
    m.add("PARITY_VERSION", PARITY_VERSION)?;
    Ok(())
}
