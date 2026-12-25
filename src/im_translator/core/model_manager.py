"""Thread-safe cache for loaded detector and recognizer instances."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

from im_translator.core.schemas import DetectorType, RecognizerBackend
from im_translator.core.settings import AppSettings

if TYPE_CHECKING:
    from im_translator.detection.base import TextDetector
    from im_translator.recognition.base import TextRecognizer


class ModelManager:
    """Caches detectors and recognizers across requests and serializes GPU inference."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.inference_lock = threading.RLock()
        self._detectors: dict[tuple[DetectorType, str, str], TextDetector] = {}
        self._recognizers: dict[
            tuple[RecognizerBackend, str, str, str, str, str] | tuple[RecognizerBackend, str, str, str, str],
            TextRecognizer,
        ] = {}

    def get_detector(
        self,
        detector_type: DetectorType,
        models_dir: Path,
        device: str = "auto",
    ) -> TextDetector:
        from im_translator.detection.registry import get_detector

        key = (detector_type, str(models_dir.resolve()), device)
        with self._lock:
            det = self._detectors.get(key)
            if det is None:
                det = get_detector(detector_type, models_dir, device=device)
                self._detectors[key] = det
            return det

    def get_recognizer(
        self,
        backend: RecognizerBackend,
        settings: AppSettings,
    ) -> TextRecognizer:
        from im_translator.recognition.registry import get_recognizer

        key = (
            backend,
            str(settings.models_path.resolve()),
            settings.device,
            settings.llm_base_url,
            settings.llm_model,
            settings.effective_llm_api_key,
        )
        legacy_key = key[:5]
        with self._lock:
            rec = self._recognizers.get(key)
            if rec is None:
                rec = self._recognizers.get(legacy_key)
            if rec is None:
                rec = get_recognizer(backend, settings)
                self._recognizers[key] = rec
            return rec

    def clear(self) -> None:
        with self._lock:
            self._detectors.clear()
            self._recognizers.clear()
