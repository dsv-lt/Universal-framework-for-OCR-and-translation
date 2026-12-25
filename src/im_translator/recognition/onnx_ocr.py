"""Lightweight ONNX Runtime OCR recognizer (PARSeq / SVTR / CTC models)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from im_translator.core.pack_loader import LoadedPack
from im_translator.core.paths import format_display_path
from im_translator.core.schemas import RecognitionOutput, RecognizerBackend
from im_translator.detection.base import ModelNotInstalledError
from im_translator.detection.craft import _select_onnx_providers
from im_translator.recognition.base import TextRecognizer


def crop_to_png_base64(crop: np.ndarray) -> str:
    """Encode a uint8 numpy crop (2D grayscale or 1/3/4-channel) as base64 PNG string."""
    if (
        not isinstance(crop, np.ndarray)
        or crop.size == 0
        or crop.ndim not in (2, 3)
        or crop.shape[0] == 0
        or crop.shape[1] == 0
    ):
        raise ValueError("Cannot encode empty crop to PNG.")

    arr = np.ascontiguousarray(crop, dtype=np.uint8)
    if arr.ndim == 2:
        img = Image.fromarray(arr).convert("RGB")
    elif arr.shape[2] == 1:
        img = Image.fromarray(arr[:, :, 0]).convert("RGB")
    elif arr.shape[2] == 3:
        img = Image.fromarray(arr)
    elif arr.shape[2] == 4:
        img = Image.fromarray(arr).convert("RGB")
    else:
        raise ValueError(f"Unsupported crop channel count: {arr.shape[2]}")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OnnxOCRRecognizer(TextRecognizer):
    """Line-level ONNX OCR recognizer with CTC greedy decoding."""

    backend_name = RecognizerBackend.ONNX_OCR

    def __init__(self, models_dir: Path, device: str = "auto", img_height: int = 32, max_width: int = 320) -> None:
        self.models_dir = models_dir
        self.device = device
        self.img_height = img_height
        self.max_width = max_width
        self._sessions: dict[str, Any] = {}

    @property
    def is_available(self) -> bool:
        try:
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def _resolve_model_path(self, pack: LoadedPack) -> Path:
        if pack.manifest.recognition.onnx_model_path:
            p = pack.resolve_path(pack.manifest.recognition.onnx_model_path)
            if p is not None and p.is_file():
                return p
            if p is not None:
                raise ModelNotInstalledError(f"ONNX OCR model not found at '{format_display_path(p)}'.")
        default_path = (self.models_dir / "ocr" / f"{pack.pack_id}.onnx").resolve()
        if not default_path.is_file():
            raise ModelNotInstalledError(
                f"ONNX OCR model not found for pack '{pack.pack_id}'. "
                f"Expected '{format_display_path(default_path)}' or recognition.onnx_model_path in manifest.yaml."
            )
        return default_path

    def _get_session(self, model_path: Path) -> Any:
        key = str(model_path)
        if key in self._sessions:
            return self._sessions[key]
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for OnnxOCRRecognizer. Install with: pip install 'im-translator[onnx]'"
            ) from exc
        providers = _select_onnx_providers(ort, self.device)
        session = ort.InferenceSession(key, providers=providers)
        self._sessions[key] = session
        return session

    def preprocess_crop(
        self,
        crop: np.ndarray,
        channels: int = 3,
        dynamic_width: bool = False,
        target_height: int | None = None,
        target_max_width: int | None = None,
    ) -> np.ndarray:
        """Aspect-ratio-preserving resize to target height and pad to target/dynamic width."""
        if (
            not isinstance(crop, np.ndarray)
            or crop.size == 0
            or crop.ndim not in (2, 3)
            or crop.shape[0] == 0
            or crop.shape[1] == 0
        ):
            raise ValueError("Cannot preprocess empty crop.")

        eff_h = target_height if (target_height is not None and target_height > 0) else self.img_height
        eff_max_w = target_max_width if (target_max_width is not None and target_max_width > 0) else self.max_width

        arr = np.ascontiguousarray(crop, dtype=np.uint8)
        if channels == 1:
            if arr.ndim == 2:
                norm_crop = arr
            elif arr.shape[2] == 1:
                norm_crop = arr[:, :, 0]
            elif arr.shape[2] in (3, 4):
                norm_crop = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
            else:
                raise ValueError(f"Unsupported crop channel count: {arr.shape[2]}")
        elif channels == 3:
            if arr.ndim == 2:
                norm_crop = np.stack((arr, arr, arr), axis=-1)
            elif arr.shape[2] == 1:
                norm_crop = np.repeat(arr, 3, axis=2)
            elif arr.shape[2] == 3:
                norm_crop = arr
            elif arr.shape[2] == 4:
                norm_crop = arr[:, :, :3]
            else:
                raise ValueError(f"Unsupported crop channel count: {arr.shape[2]}")
        else:
            raise ValueError(f"Unsupported target channels: {channels}; expected 1 or 3.")

        h, w = norm_crop.shape[:2]
        scale = eff_h / max(float(h), 1.0)
        scaled_w = max(1, int(round(w * scale)))

        if dynamic_width:
            canvas_w = max(eff_max_w, min(2048, scaled_w))
            new_w = min(canvas_w, scaled_w)
            new_h = eff_h
        else:
            canvas_w = eff_max_w
            if scaled_w <= eff_max_w:
                new_w = scaled_w
                new_h = eff_h
            else:
                # Preserve aspect ratio within fixed width instead of crushing horizontally
                fit_scale = eff_max_w / max(float(w), 1.0)
                new_w = eff_max_w
                new_h = max(1, min(eff_h, int(round(h * fit_scale))))

        resized = cv2.resize(norm_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        if resized.ndim == 2:
            resized = resized[:, :, None]

        canvas = np.zeros((eff_h, canvas_w, channels), dtype=np.float32)
        y_off = (eff_h - new_h) // 2
        canvas[y_off : y_off + new_h, :new_w, :] = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.transpose(canvas, (2, 0, 1))[None, ...]
        return tensor.astype(np.float32)

    @staticmethod
    def _softmax_logits(logits: np.ndarray, charset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(logits, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        expected_classes = len(charset) + 1
        if arr.shape[-1] != expected_classes:
            raise ValueError(
                f"ONNX OCR logit class dimension {arr.shape[-1]} does not match len(charset)+1 ({expected_classes})."
            )
        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
        return arr, np.argmax(probs, axis=-1), np.max(probs, axis=-1)

    @staticmethod
    def ctc_greedy_decode(logits: np.ndarray, charset: str, blank_idx: int = 0) -> tuple[str, float]:
        """Decode (T, C) CTC logits into text and mean token probability."""
        _, best_indices, best_probs = OnnxOCRRecognizer._softmax_logits(logits, charset)

        chars: list[str] = []
        confidences: list[float] = []
        prev = blank_idx
        for idx, prob in zip(best_indices.tolist(), best_probs.tolist()):
            if idx != blank_idx and idx != prev:
                char_pos = idx - 1 if idx > blank_idx else idx
                if 0 <= char_pos < len(charset):
                    chars.append(charset[char_pos])
                    confidences.append(float(prob))
            prev = idx

        mean_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
        return "".join(chars), round(mean_conf, 4)

    @staticmethod
    def autoregressive_greedy_decode(logits: np.ndarray, charset: str, eos_idx: int = 0) -> tuple[str, float]:
        """Decode (T, C) autoregressive (e.g. PARSeq) logits preserving repeated characters."""
        _, best_indices, best_probs = OnnxOCRRecognizer._softmax_logits(logits, charset)

        chars: list[str] = []
        confidences: list[float] = []
        for idx, prob in zip(best_indices.tolist(), best_probs.tolist()):
            if idx == eos_idx:
                break
            char_pos = idx - 1 if idx > eos_idx else idx
            if 0 <= char_pos < len(charset):
                chars.append(charset[char_pos])
                confidences.append(float(prob))

        mean_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
        return "".join(chars), round(mean_conf, 4)

    def recognize(self, crops: list[np.ndarray], pack: LoadedPack) -> list[RecognitionOutput]:
        if not crops:
            return []
        model_path = self._resolve_model_path(pack)
        session = self._get_session(model_path)
        input_meta = session.get_inputs()[0]
        input_name = input_meta.name
        shape = input_meta.shape
        channels = shape[1] if len(shape) == 4 and isinstance(shape[1], int) and shape[1] in (1, 3) else 3
        target_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else self.img_height
        dynamic_width = len(shape) == 4 and (not isinstance(shape[3], int) or shape[3] <= 0)
        target_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0 else self.max_width
        decoder_mode = pack.manifest.recognition.onnx_decoder

        results: list[RecognitionOutput] = []
        for crop in crops:
            tensor = self.preprocess_crop(
                crop,
                channels=channels,
                dynamic_width=dynamic_width,
                target_height=target_h,
                target_max_width=target_w,
            )
            logits = session.run(None, {input_name: tensor})[0]
            if decoder_mode == "autoregressive":
                text, conf = self.autoregressive_greedy_decode(logits, pack.manifest.script.charset)
            else:
                text, conf = self.ctc_greedy_decode(logits, pack.manifest.script.charset)
            results.append(
                RecognitionOutput(
                    text=text,
                    confidence=conf,
                    backend=self.backend_name,
                    raw_metadata={"model_path": str(model_path), "decoder": decoder_mode},
                )
            )
        return results
