"""PyTorch + PEFT Vision-Language Model recognizer (Qwen2.5-VL + per-pack LoRA)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from im_translator.core.pack_loader import LoadedPack
from im_translator.core.paths import format_display_path
from im_translator.core.schemas import RecognitionOutput, RecognizerBackend
from im_translator.detection.base import ModelNotInstalledError
from im_translator.recognition.base import TextRecognizer


class VLMPeftRecognizer(TextRecognizer):
    """VLM recognizer backed by Transformers + PEFT adapters with lazy imports."""

    backend_name = RecognizerBackend.VLM_PEFT

    def __init__(self, models_dir: Path, device: str = "auto") -> None:
        self.models_dir = models_dir
        self.device = device
        self._base_models: dict[str, Any] = {}
        self._peft_models: dict[str, Any] = {}
        self._loaded_adapters: dict[str, set[str]] = {}
        self._processors: dict[str, Any] = {}

    @property
    def is_available(self) -> bool:
        try:
            import peft  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_processor(self, proc_src: str) -> Any:
        if proc_src in self._processors:
            return self._processors[proc_src]
        try:
            from transformers import AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "torch, transformers, and peft are required for VLMPeftRecognizer. "
                "Install with: pip install 'im-translator[vlm]'"
            ) from exc

        try:
            processor = AutoProcessor.from_pretrained(proc_src, local_files_only=True)
        except OSError:
            processor = AutoProcessor.from_pretrained(proc_src)
        min_px = 128 * 28 * 28
        max_px = 512 * 28 * 28
        if hasattr(processor, "image_processor"):
            if hasattr(processor.image_processor, "size") and isinstance(processor.image_processor.size, dict):
                processor.image_processor.size = {"shortest_edge": min_px, "longest_edge": max_px}
            if hasattr(processor.image_processor, "min_pixels"):
                processor.image_processor.min_pixels = min_px
            if hasattr(processor.image_processor, "max_pixels"):
                processor.image_processor.max_pixels = max_px
        self._processors[proc_src] = processor
        return processor

    def _load_model(self, base_model_id: str, adapter_path: Path | None) -> tuple[Any, Any, str | None]:
        try:
            import torch
            from peft import PeftModel
            from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "torch, transformers, and peft are required for VLMPeftRecognizer. "
                "Install with: pip install 'im-translator[vlm]'"
            ) from exc

        proc_src = (
            str(adapter_path)
            if (adapter_path is not None and (adapter_path / "preprocessor_config.json").exists())
            else base_model_id
        )
        processor = self._load_processor(proc_src)

        if base_model_id not in self._base_models:
            use_cuda = self.device in ("auto", "cuda") and torch.cuda.is_available()
            use_mps = (
                self.device in ("auto", "mps")
                and not use_cuda
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
            bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if bf16_ok else (torch.float16 if (use_cuda or use_mps) else torch.float32)
            device_map: str | None = "auto" if use_cuda else None
            has_bnb = importlib.util.find_spec("bitsandbytes") is not None

            load_kwargs: dict[str, Any] = {}
            if device_map is not None:
                load_kwargs["device_map"] = device_map
            if use_cuda and has_bnb:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )

            def _load_base(local_only: bool) -> Any:
                kw = dict(load_kwargs)
                if local_only:
                    kw["local_files_only"] = True
                try:
                    return Qwen2_5_VLForConditionalGeneration.from_pretrained(base_model_id, dtype=dtype, **kw)
                except TypeError:
                    return Qwen2_5_VLForConditionalGeneration.from_pretrained(base_model_id, torch_dtype=dtype, **kw)

            try:
                base_model = _load_base(local_only=True)
            except OSError:
                base_model = _load_base(local_only=False)
            if use_mps:
                base_model = base_model.to("mps")
            base_model.eval()
            self._base_models[base_model_id] = base_model

        base_model = self._base_models[base_model_id]
        if adapter_path is None:
            if base_model_id in self._peft_models:
                return self._peft_models[base_model_id], processor, "__disable__"
            return base_model, processor, None

        adapter_key = "adapter_" + hashlib.sha256(str(adapter_path.resolve()).encode("utf-8")).hexdigest()[:12]
        if base_model_id not in self._peft_models:
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_path), adapter_name=adapter_key)
            peft_model.eval()
            self._peft_models[base_model_id] = peft_model
            self._loaded_adapters[base_model_id] = {adapter_key}
        else:
            peft_model = self._peft_models[base_model_id]
            loaded_set = self._loaded_adapters.setdefault(base_model_id, set())
            if adapter_key not in loaded_set:
                peft_model.load_adapter(str(adapter_path), adapter_name=adapter_key)
                loaded_set.add(adapter_key)
            peft_model.set_adapter(adapter_key)

        return peft_model, processor, adapter_key

    def recognize(self, crops: list[np.ndarray], pack: LoadedPack) -> list[RecognitionOutput]:
        if not crops:
            return []

        base_model = pack.manifest.recognition.vlm_base_model or "Qwen/Qwen2.5-VL-3B-Instruct"
        adapter_path: Path | None = None
        if pack.manifest.recognition.vlm_adapter_path:
            adapter_path = pack.resolve_path(pack.manifest.recognition.vlm_adapter_path)
            if adapter_path is None or not adapter_path.exists():
                raise ModelNotInstalledError(
                    f"VLM LoRA adapter not found at '{format_display_path(adapter_path) if adapter_path else adapter_path}' for pack '{pack.pack_id}'."
                )

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "torch, transformers, and peft are required for VLMPeftRecognizer. "
                "Install with: pip install 'im-translator[vlm]'"
            ) from exc

        model, processor, adapter_mode = self._load_model(base_model, adapter_path)
        prompt = pack.manifest.recognition.vlm_prompt

        ctx = model.disable_adapter() if adapter_mode == "__disable__" else contextlib.nullcontext()
        outputs: list[RecognitionOutput] = []
        with ctx, torch.inference_mode():
            for crop in crops:
                pil_img = Image.fromarray(crop.astype(np.uint8)).convert("RGB")
                w, h = pil_img.size
                if w < 32 or h < 32:
                    scale = max(32.0 / max(w, 1), 32.0 / max(h, 1))
                    pil_img = pil_img.resize(
                        (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                        Image.Resampling.BICUBIC,
                    )
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pil_img},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                text_prompt = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(
                    text=[text_prompt],
                    images=[pil_img],
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)
                generated_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
                trimmed = [
                    out_ids[len(in_ids) :]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                decoded = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
                outputs.append(
                    RecognitionOutput(
                        text=decoded,
                        confidence=None,
                        backend=self.backend_name,
                        raw_metadata={
                            "base_model": base_model,
                            "adapter_path": str(adapter_path) if adapter_path else None,
                        },
                    )
                )
        return outputs
