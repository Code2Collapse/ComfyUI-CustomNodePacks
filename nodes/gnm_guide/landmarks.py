"""GLR v4 dense face landmarks (729 points on the GNM head) through LiteRT on the CPU, in the ComfyUI process.

PORTED FROM: ComfyUI-MFM gnm_predictors.py (https://github.com/alisson-anjos/ComfyUI-MFM, commit
342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0), itself matching google-gnm's predictors (Apache-2.0).
Changes: only the landmark model, its framing (Rectangle / ROI), the box and the weights are kept (no downloader, GMR,
large model, trackers or drawing); LiteRT is imported on first use with a plain-English error.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import json
from pathlib import Path
import sys
import threading
from typing import Any

import cv2
import numpy as np

_OPENCV_MAX_SIZE = int(np.iinfo(np.short).max)
_PRESCALE_FACTOR = 2.0
_MIN_LANDMARKS_FOR_BOX = 2
_MIN_BOX_SIZE = 1.0


class LiteRTMissing(RuntimeError):
    """ai-edge-litert is not installed. The message holds the exact command."""

    def __init__(self, why: str = ""):
        super().__init__(
            "Face Guide GNM needs the Python package 'ai-edge-litert' (Google LiteRT, Apache-2.0; it runs the face "
            "landmark model on the CPU) and it is not installed. Install it into ComfyUI's Python, then restart "
            f'ComfyUI:\n    "{sys.executable}" -m pip install ai-edge-litert' + (f"\n(import error: {why})" if why else ""))


def require_litert():
    """The LiteRT compiled_model module, or LiteRTMissing."""
    try:
        from ai_edge_litert import compiled_model
        return compiled_model
    except Exception as exc:  # noqa: BLE001 - also a broken DLL: same remedy
        raise LiteRTMissing(f"{type(exc).__name__}: {exc}") from exc


def _padding_mode_to_border_mode(padding_mode: str) -> int:
    match (padding_mode or "").strip().lower():
        case "" | "replicate":
            return cv2.BORDER_REPLICATE
        case "constant":
            return cv2.BORDER_CONSTANT
        case "reflect":
            return cv2.BORDER_REFLECT
        case _:
            raise ValueError(f"Unsupported padding mode: {padding_mode!r}")


@dataclasses.dataclass(frozen=True, kw_only=True)
class Rectangle:
    top_left: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    size: np.ndarray = dataclasses.field(default_factory=lambda: np.ones(2, dtype=np.float32))

    def __post_init__(self) -> None:
        tl = np.asarray(self.top_left, dtype=np.float32)
        sz = np.asarray(self.size, dtype=np.float32)
        if tl.shape != (2,) or sz.shape != (2,):
            raise ValueError("Expecting top_left and size to be 2D.")
        object.__setattr__(self, "top_left", tl)
        object.__setattr__(self, "size", sz)

    @property
    def top(self) -> float:
        return float(self.top_left[1])

    @property
    def left(self) -> float:
        return float(self.top_left[0])

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def width(self) -> float:
        return float(self.size[0])

    @property
    def height(self) -> float:
        return float(self.size[1])

    @property
    def center(self) -> np.ndarray:
        return self.top_left + self.size / 2.0

    @property
    def bottom_right(self) -> np.ndarray:
        return self.top_left + self.size

    @property
    def xyxy(self) -> np.ndarray:
        return np.concatenate([self.top_left, self.bottom_right], axis=0).astype(np.float32)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0

    def intersection(self, other: "Rectangle") -> "Rectangle":
        tl = np.maximum(self.top_left, other.top_left)
        br = np.minimum(self.bottom_right, other.bottom_right)
        return Rectangle(top_left=tl, size=np.maximum(br - tl, 0.0))

    def clip_to_image(self, image_width: float, image_height: float) -> "Rectangle":
        tl = np.maximum(self.top_left, 0.0)
        br = np.minimum(self.bottom_right, np.array([float(image_width), float(image_height)], dtype=np.float32))
        return Rectangle(top_left=tl, size=np.maximum(br - tl, 0.0))

    def iou(self, other: "Rectangle") -> float:
        if self.is_empty or other.is_empty:
            return 0.0
        inter = self.intersection(other).area
        union = self.area + other.area - inter
        return 0.0 if union <= 0.0 else float(inter / union)

    def expand(self, factor: float) -> "Rectangle":
        new_size = self.size * (1.0 + factor)
        return Rectangle(top_left=self.center - new_size / 2.0, size=new_size)

    def set_aspect_ratio(self, aspect_ratio: float) -> "Rectangle":
        new_h1 = self.width * (1.0 / aspect_ratio)
        area1 = self.width * new_h1
        new_w2 = self.height * aspect_ratio
        area2 = new_w2 * self.height
        new_w = self.width if area2 < area1 else new_w2
        new_h = new_h1 if area2 < area1 else self.height
        new_size = np.array([new_w, new_h], dtype=np.float32)
        return Rectangle(top_left=self.center - new_size / 2.0, size=new_size)

    def get_affine_transform_to(self, other: "Rectangle") -> np.ndarray:
        scale = other.size / self.size
        delta = -self.top_left * scale + other.top_left
        return np.hstack([np.diag(scale), delta[:, np.newaxis]])

    def contains(self, points: np.ndarray) -> np.ndarray:
        return np.all(points >= self.top_left, axis=-1) & np.all(points <= self.bottom_right, axis=-1)

    @classmethod
    def from_points(cls, points: np.ndarray) -> "Rectangle":
        if not (points.ndim == 2 and points.shape[-1] == 2):
            raise ValueError("points must be shaped (N, 2).")
        return cls(top_left=np.min(points, axis=0), size=np.ptp(points, axis=0))

    @classmethod
    def from_image(cls, image: np.ndarray) -> "Rectangle":
        h, w = image.shape[:2]
        return cls(top_left=np.zeros(2, dtype=np.float32), size=(w, h))


@dataclasses.dataclass(frozen=True, kw_only=True)
class BoundingBox(Rectangle):
    confidence: float = 1.0

    @classmethod
    def from_points(cls, points: np.ndarray, confidence: float = 1.0) -> "BoundingBox":  # type: ignore[override]
        if not (points.ndim == 2 and points.shape[-1] == 2):
            raise ValueError("points must be shaped (N, 2).")
        return cls(top_left=np.min(points, axis=0), size=np.ptp(points, axis=0), confidence=float(confidence))


@dataclasses.dataclass(frozen=True, kw_only=True)
class ROI:
    source_rectangle: Rectangle
    destination_rectangle: Rectangle

    @property
    def destination_size(self) -> tuple[int, int]:
        return (int(self.destination_rectangle.width), int(self.destination_rectangle.height))

    def validate(self) -> None:
        if (
            not np.all(np.isfinite(self.source_rectangle.top_left))
            or not np.all(np.isfinite(self.source_rectangle.size))
            or self.source_rectangle.is_empty
        ):
            raise ValueError(f"ROI has an invalid or empty source rectangle: {self.source_rectangle}.")
        if (
            not np.all(np.isfinite(self.destination_rectangle.top_left))
            or not np.all(np.isfinite(self.destination_rectangle.size))
            or self.destination_rectangle.is_empty
        ):
            raise ValueError(f"ROI has an invalid or empty destination rectangle: {self.destination_rectangle}.")
        dw, dh = self.destination_size
        if dw < 1 or dh < 1:
            raise ValueError(f"ROI destination size must be at least 1x1 pixels, got {self.destination_rectangle.size}.")

    @property
    def source_to_roi_transform(self) -> np.ndarray:
        return self.source_rectangle.get_affine_transform_to(self.destination_rectangle)

    @property
    def roi_to_source_transform(self) -> np.ndarray:
        return self.destination_rectangle.get_affine_transform_to(self.source_rectangle)

    @property
    def roi_scale(self) -> float:
        return float(np.mean(self.destination_rectangle.size / self.source_rectangle.size))

    @property
    def is_source_empty(self) -> bool:
        return self.source_rectangle.is_empty

    @property
    def exceeds_opencv_max_size(self) -> bool:
        dw, dh = self.destination_rectangle.size
        return dh >= _OPENCV_MAX_SIZE or dw >= _OPENCV_MAX_SIZE

    def _prescaled_height_width(self, hw: tuple[int, int]) -> tuple[int, int] | None:
        scale = self.roi_scale * _PRESCALE_FACTOR
        if scale < 1.0:
            h, w = hw
            return (int(round(scale * h)), int(round(scale * w)))
        return None

    def will_prescale_to_empty(self, hw: tuple[int, int]) -> bool:
        prescaled = self._prescaled_height_width(hw)
        if prescaled is None:
            return False
        sh, sw = prescaled
        return sh <= 0 or sw <= 0

    def will_trigger_opencv_error(self, hw: tuple[int, int]) -> bool:
        if self.exceeds_opencv_max_size:
            return True
        prescaled = self._prescaled_height_width(hw)
        if prescaled is not None:
            sh, sw = prescaled
            return sh <= 0 or sw <= 0 or sh >= _OPENCV_MAX_SIZE or sw >= _OPENCV_MAX_SIZE
        h, w = hw
        return h >= _OPENCV_MAX_SIZE or w >= _OPENCV_MAX_SIZE

    def extract_image(self, source_image: np.ndarray, border_mode: int = cv2.BORDER_REPLICATE) -> np.ndarray:
        if self.will_trigger_opencv_error(source_image.shape[:2]):
            h, w = source_image.shape[:2]
            raise ValueError(
                f"Image or ROI size too large for OpenCV warpAffine: image=({h}, {w}), "
                f"dest={self.destination_rectangle.size}, max={_OPENCV_MAX_SIZE}."
            )
        transform = self.source_to_roi_transform
        scale = self.roi_scale * _PRESCALE_FACTOR
        if scale < 1.0:
            src = cv2.resize(source_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            transform = transform @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
        else:
            src = source_image
        return cv2.warpAffine(
            src,
            transform,
            self.destination_size,
            flags=cv2.INTER_LINEAR,
            borderMode=border_mode,
        )

    @classmethod
    def from_box(cls, box: Rectangle, roi_size: tuple[int, int], expansion_factor: float = 0.0) -> "ROI":
        rw, rh = roi_size
        src = box.set_aspect_ratio(rw / rh).expand(expansion_factor)
        return cls(source_rectangle=src, destination_rectangle=Rectangle(size=(rw, rh)))

    @classmethod
    def from_points(
        cls,
        points: np.ndarray,
        roi_size: tuple[int, int],
        expansion_factor: float = 0.0,
        *,
        image_size: tuple[int, int] | None = None,
        weights: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        clip_to_image: bool | None = None,
    ) -> "ROI":
        if clip_to_image is None:
            clip_to_image = image_size is not None
        if clip_to_image and image_size is None:
            raise ValueError("image_size must be provided when clip_to_image is True.")
        pts = np.asarray(points, dtype=np.float32)
        valid = np.all(np.isfinite(pts), axis=-1)
        if weights is not None:
            w = np.asarray(weights, dtype=np.float32)
            valid = valid & np.isfinite(w) & (w > 0.0)
        if mask is not None:
            valid = valid & np.asarray(mask, dtype=bool)
        if not np.any(valid):
            raise ValueError("At least one finite valid point is required to compute an ROI.")
        pts = pts[valid]
        if clip_to_image:
            assert image_size is not None
            iw, ih = image_size
            pts = np.clip(pts, (0.0, 0.0), (float(iw), float(ih)))
        box = Rectangle.from_points(pts)
        if box.is_empty:
            raise ValueError(f"Valid points produce a degenerate zero-area bounding box: {tuple(box.size)}.")
        return cls.from_box(box, roi_size, expansion_factor)

    @classmethod
    def from_image(cls, image: np.ndarray, roi_size: tuple[int, int], expansion_factor: float = 0.0) -> "ROI":
        return cls.from_box(Rectangle.from_image(image), roi_size, expansion_factor)


def _extract_signature_shapes(model_bytes: bytes) -> dict[str, tuple[dict[str, tuple[int | None, ...]], dict[str, tuple[int | None, ...]]]]:
    from ai_edge_litert.tools import flatbuffer_utils

    if len(model_bytes) < 8:
        return {}
    model = flatbuffer_utils.Model.GetRootAs(model_bytes, 0)
    num_subgraphs = model.SubgraphsLength()
    result: dict[str, tuple[dict[str, tuple[int | None, ...]], dict[str, tuple[int | None, ...]]]] = {}

    def _dec(raw: bytes | str | None) -> str:
        if raw is None:
            return ""
        return raw.decode("utf-8") if isinstance(raw, bytes) else raw

    def _shape(tensor: Any) -> tuple[int | None, ...]:
        if tensor.ShapeSignatureLength() > 0:
            dims = [tensor.ShapeSignature(i) for i in range(tensor.ShapeSignatureLength())]
        else:
            dims = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
        return tuple(None if int(d) == -1 else int(d) for d in dims)

    for sig_idx in range(model.SignatureDefsLength()):
        sig_def = model.SignatureDefs(sig_idx)
        if sig_def is None:
            continue
        sub_idx = sig_def.SubgraphIndex()
        if not (0 <= sub_idx < num_subgraphs):
            continue
        sub = model.Subgraphs(sub_idx)
        if sub is None:
            continue
        n_tensors = sub.TensorsLength()

        def _read_io(length: int, getter: Any, s: Any = sub, tc: int = n_tensors) -> dict[str, tuple[int | None, ...]]:
            shapes: dict[str, tuple[int | None, ...]] = {}
            for i in range(length):
                tmap = getter(i)
                if tmap is None:
                    continue
                tidx = tmap.TensorIndex()
                if not (0 <= tidx < tc):
                    continue
                tensor = s.Tensors(tidx)
                if tensor is None:
                    continue
                shapes[_dec(tmap.Name())] = _shape(tensor)
            return shapes

        result[_dec(sig_def.SignatureKey())] = (
            _read_io(sig_def.InputsLength(), sig_def.Inputs),
            _read_io(sig_def.OutputsLength(), sig_def.Outputs),
        )
    return result


class TFLiteRunner:
    """Thread-safe LiteRT CompiledModel wrapper with dynamic batch support."""

    def __init__(self, model_path: str | Path, num_threads: int | None = None):
        cm_mod = require_litert()

        self._cm_mod = cm_mod
        self._lock = threading.Lock()
        self._closed = False
        self._buffer_cache: dict[str, tuple] = {}

        model_bytes = Path(model_path).read_bytes()
        cpu_opts = cm_mod.CpuOptions(num_threads=int(num_threads)) if num_threads else None
        opts = cm_mod.Options(hardware_accelerators=cm_mod.HardwareAccelerator.CPU, cpu_options=cpu_opts)
        self._compiled = cm_mod.CompiledModel.from_buffer(model_bytes, options=opts)
        self._sig_list = self._compiled.get_signature_list()
        sig_shapes = _extract_signature_shapes(model_bytes)

        self.input_specs: dict[str, dict[str, tuple[tuple[int | None, ...], np.dtype]]] = {}
        self.output_specs: dict[str, dict[str, tuple[tuple[int | None, ...], np.dtype]]] = {}
        for sig in self._sig_list:
            in_ov, out_ov = sig_shapes.get(sig, ({}, {}))
            self.input_specs[sig] = self._to_specs(self._compiled.get_input_tensor_details(sig), in_ov)
            self.output_specs[sig] = self._to_specs(self._compiled.get_output_tensor_details(sig), out_ov)

    @staticmethod
    def _to_specs(details: Mapping[str, Any], overrides: Mapping[str, tuple[int | None, ...]]):
        out: dict[str, tuple[tuple[int | None, ...], np.dtype]] = {}
        for name, d in details.items():
            if name in overrides:
                shape = overrides[name]
            else:
                raw = d.get("shape_signature", d["shape"])
                shape = tuple(None if int(x) == -1 else int(x) for x in raw)
            out[name] = (shape, np.dtype(d["dtype"]))
        return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._buffer_cache.clear()
            self._compiled.close()

    def __call__(self, inputs: Mapping[str, np.ndarray], *, signature: str) -> dict[str, np.ndarray]:
        if signature not in self._sig_list:
            raise ValueError(f"Signature {signature!r} not in {tuple(self._sig_list.keys())}")
        in_specs = self.input_specs[signature]
        out_specs = self.output_specs[signature]
        arrays: dict[str, np.ndarray] = {}
        for name, (shape_spec, dtype) in in_specs.items():
            val = np.ascontiguousarray(inputs[name])
            if val.dtype != dtype:
                raise ValueError(f"Input {name!r} dtype {val.dtype}, expected {dtype}.")
            if len(val.shape) != len(shape_spec) or any(e is not None and a != e for a, e in zip(val.shape, shape_spec)):
                raise ValueError(f"Input {name!r} shape {val.shape} incompatible with {shape_spec}.")
            arrays[name] = val

        batch_sizes = {
            arr.shape[0]
            for name, arr in arrays.items()
            if arr.ndim > 0 and in_specs[name][0] and in_specs[name][0][0] is None
        }
        inferred_batch = next(iter(batch_sizes)) if len(batch_sizes) == 1 else None
        shapes_key = tuple((k, arrays[k].shape) for k in sorted(arrays.keys()))

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot invoke TFLiteRunner after close().")
            cached = self._buffer_cache.get(signature)
            if cached is not None and cached[0] == shapes_key:
                _, in_bufs, out_bufs, out_layouts = cached
            else:
                self._buffer_cache.pop(signature, None)
                cur_details = self._compiled.get_input_tensor_details(signature)
                for name, val in arrays.items():
                    cur_shape = tuple(int(x) for x in cur_details[name]["shape"])
                    if cur_shape != val.shape:
                        self._compiled.resize_input_tensor_by_name(signature, name, list(val.shape), strict=True)
                out_details = self._compiled.get_output_tensor_details(signature)
                out_names = self._sig_list[signature]["outputs"]
                in_bufs = {n: self._compiled.create_input_buffer_by_name(signature, n) for n in arrays}
                out_bufs = {}
                out_layouts = {}
                for n in out_names:
                    rt_shape = tuple(int(x) for x in out_details[n]["shape"])
                    dt = np.dtype(out_details[n]["dtype"])
                    spec_shape = out_specs[n][0]
                    if inferred_batch is not None and spec_shape and spec_shape[0] is None and rt_shape and rt_shape[0] != inferred_batch:
                        out_shape = (inferred_batch, *rt_shape[1:])
                        if rt_shape[0] < inferred_batch:
                            out_bufs[n] = self._cm_mod.TensorBuffer.create_from_host_memory(np.zeros(out_shape, dtype=dt))
                        else:
                            out_bufs[n] = self._compiled.create_output_buffer_by_name(signature, n)
                        out_layouts[n] = (out_shape, dt)
                    else:
                        out_bufs[n] = self._compiled.create_output_buffer_by_name(signature, n)
                        out_layouts[n] = (rt_shape, dt)
                self._buffer_cache[signature] = (shapes_key, in_bufs, out_bufs, out_layouts)

            for name, val in arrays.items():
                in_bufs[name].write(val)
            self._compiled.run_by_name(signature, in_bufs, out_bufs)
            outputs: dict[str, np.ndarray] = {}
            for name, buf in out_bufs.items():
                shape, dt = out_layouts[name]
                numel = int(np.prod(shape)) if shape else 1
                outputs[name] = buf.read(numel, dt).reshape(shape).copy()
            return outputs


# --------------------------------------------------------------------------
# LandmarkModel
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class Dense2DLandmarks:
    coordinates: np.ndarray
    sigmas: np.ndarray | None = None
    rois: Sequence[ROI] | None = None

    @functools.cached_property
    def normalized_sigmas(self) -> np.ndarray | None:
        if self.sigmas is None or self.rois is None:
            return None
        roi_sizes = np.asarray([roi.destination_rectangle.size for roi in self.rois], dtype=np.float32)
        if self.sigmas.shape[-1] == 2:
            scale = roi_sizes[:, np.newaxis, :]
        else:
            scale = np.mean(roi_sizes, axis=-1)[:, np.newaxis, np.newaxis]
        return np.asarray(self.sigmas / scale, dtype=np.float32)

    @functools.cached_property
    def roi_to_source_transforms(self) -> np.ndarray:
        assert self.rois is not None
        return np.asarray([roi.roi_to_source_transform for roi in self.rois], dtype=np.float32)

    @functools.cached_property
    def image_coordinates(self) -> np.ndarray:
        tf = self.roi_to_source_transforms
        return np.asarray(
            np.einsum("bij,bnj->bni", tf[..., :2], self.coordinates) + tf[:, np.newaxis, :, 2],
            dtype=np.float32,
        )

    @functools.cached_property
    def image_sigmas(self) -> np.ndarray | None:
        if self.sigmas is None or self.rois is None:
            return None
        scales = np.array([roi.roi_scale for roi in self.rois])
        return np.asarray(self.sigmas / scales[:, np.newaxis, np.newaxis], dtype=np.float32)


def _pad_batch_axis(arr: np.ndarray, target_b: int) -> np.ndarray:
    pad = target_b - arr.shape[0]
    if pad <= 0:
        return arr
    return np.concatenate([arr, np.repeat(arr[-1:], pad, axis=0)], axis=0)


class LandmarkModel:
    """Native LiteRT GNM v4 729-landmark model."""

    def __init__(self, model_dir: str | Path, num_threads: int | None = None, signature: str | None = None):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.signature = signature or self.metadata.get("default_signature", "serving_default")
        sig_entry = next(s for s in self.metadata["signatures"] if s["signature_name"] == self.signature)
        task = next(t["landmarks"] for t in sig_entry["tasks"] if "landmarks" in t)
        self.image_key: str = task.get("image_key") or "image"
        self.coordinates_key: str = task["coordinates_key"]
        self.variances_key: str = task["variances_key"]
        self.landmark_indices = np.asarray(task.get("landmark_indices", []), dtype=np.int32)
        conn_raw = task.get("connectivity", [])
        self.connectivity = (
            np.asarray([[c["first"], c["second"]] for c in conn_raw], dtype=np.int32) if conn_raw else None
        )

        roi_info = self.metadata["roi_info"]
        self.roi_size: tuple[int, int] = (int(roi_info["roi_size"]["width"]), int(roi_info["roi_size"]["height"]))
        self.roi_expansion_factor: float = float(roi_info.get("expansion_factor", 0.0))
        self.crop_to_image: bool = bool(roi_info.get("crop_to_image", False))
        self.use_full_image: bool = bool(roi_info.get("use_full_image", False))
        self.border_mode: int = _padding_mode_to_border_mode(roi_info.get("padding_mode", ""))

        self.runner = TFLiteRunner(model_dir / "model.tflite", num_threads=num_threads)
        img_shape = self.runner.input_specs[self.signature][self.image_key][0]
        self.batch_size: int | None = img_shape[0] if img_shape else None

    def close(self) -> None:
        self.runner.close()

    def roi_from_box(self, box: Rectangle) -> ROI:
        return ROI.from_box(box, self.roi_size, self.roi_expansion_factor)

    def roi_from_points(self, points: np.ndarray, *, image_size: tuple[int, int] | None = None, clip_to_image: bool | None = None) -> ROI:
        return ROI.from_points(
            points, self.roi_size, self.roi_expansion_factor, image_size=image_size, clip_to_image=clip_to_image
        )

    def _run_raw(self, images_roi: np.ndarray, batch_size: int | None = None) -> dict[str, np.ndarray]:
        n = images_roi.shape[0]
        bs = self.batch_size if self.batch_size is not None else (batch_size or 32)
        chunks = []
        for s in range(0, n, bs):
            e = min(n, s + bs)
            clen = e - s
            chunk = images_roi[s:e]
            if self.batch_size is not None and clen < self.batch_size:
                out = self.runner({self.image_key: _pad_batch_axis(chunk, self.batch_size)}, signature=self.signature)
                out = {k: v[:clen] for k, v in out.items()}
            else:
                out = self.runner({self.image_key: chunk}, signature=self.signature)
            chunks.append(out)
        if len(chunks) == 1:
            return chunks[0]
        return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

    def _decode(self, raw: Mapping[str, np.ndarray], rois: Sequence[ROI]) -> Dense2DLandmarks:
        coords = np.asarray(raw[self.coordinates_key], dtype=np.float32)
        variances = np.asarray(raw[self.variances_key], dtype=np.float32)
        sigmas = np.sqrt(np.maximum(variances, np.float32(0.0)))
        if sigmas.ndim == 2:
            sigmas = sigmas[..., np.newaxis]
        return Dense2DLandmarks(coordinates=coords, sigmas=sigmas, rois=tuple(rois))

    def predict_from_rois(
        self,
        images: Sequence[np.ndarray] | np.ndarray,
        rois: Sequence[ROI],
        *,
        batch_size: int | None = None,
        refinement_steps: int = 0,
    ) -> Dense2DLandmarks:
        if not rois:
            raise ValueError("rois must not be empty.")
        cur_rois = list(rois)
        crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(cur_rois, images)], axis=0)
        preds = self._decode(self._run_raw(crops, batch_size=batch_size), cur_rois)
        for _ in range(refinement_steps):
            new_rois: list[ROI] = []
            for img, fc, prev_roi in zip(images, preds.image_coordinates, cur_rois):
                h, w = img.shape[:2]
                try:
                    cand = self.roi_from_points(fc, image_size=(w, h), clip_to_image=self.crop_to_image)
                except ValueError:
                    cand = prev_roi
                new_rois.append(cand)
            cur_rois = new_rois
            crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(cur_rois, images)], axis=0)
            preds = self._decode(self._run_raw(crops, batch_size=batch_size), cur_rois)
        return preds

    def predict_from_image(
        self,
        image: np.ndarray,
        *,
        roi: ROI | None = None,
        refinement_steps: int | None = None,
    ) -> Dense2DLandmarks:
        if refinement_steps is None:
            refinement_steps = 0 if roi is not None else 2
        if roi is None:
            roi = ROI.from_image(image, self.roi_size, self.roi_expansion_factor)
        return self.predict_from_rois([image], [roi], refinement_steps=refinement_steps)




def extract_tight_box(
    *,
    image_coordinates: np.ndarray,
    normalized_sigmas: np.ndarray,
    image_rectangle: Rectangle,
    crop_to_image: bool,
) -> BoundingBox | None:
    if np.any(normalized_sigmas < 0.0):
        raise ValueError(f"normalized_sigmas must be non-negative, got min {float(np.nanmin(normalized_sigmas))!r}.")
    finite = np.all(np.isfinite(image_coordinates), axis=-1)
    if int(np.count_nonzero(finite)) < _MIN_LANDMARKS_FOR_BOX:
        return None
    valid_coords = image_coordinates[finite]
    valid_sigmas = normalized_sigmas[finite]
    if crop_to_image:
        in_img = image_rectangle.contains(valid_coords)
        if not np.any(in_img):
            return None
        box_pts = np.clip(valid_coords, (0.0, 0.0), (image_rectangle.width, image_rectangle.height))
        scored = valid_sigmas[in_img]
    else:
        box_pts = valid_coords
        scored = valid_sigmas
    if np.any(np.isnan(scored)):
        return None
    conf = 1.0 / (1.0 + float(np.mean(scored, dtype=np.float64)))
    box = BoundingBox.from_points(box_pts, confidence=conf)
    if (
        not np.all(np.isfinite(box.top_left))
        or not np.all(np.isfinite(box.size))
        or box.width < _MIN_BOX_SIZE
        or box.height < _MIN_BOX_SIZE
        or image_rectangle.intersection(box).is_empty
    ):
        return None
    return box
