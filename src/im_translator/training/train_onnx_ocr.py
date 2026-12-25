"""ONNX OCR (CTC) training plan builder, TinyCRNN PyTorch trainer, and ONNX exporter."""

from __future__ import annotations

import importlib.util
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any

from im_translator.core.pack_loader import load_pack
from im_translator.core.paths import safe_resolve_under, validate_pack_id
from im_translator.training.schemas import TrainOnnxOCRConfig


def check_train_onnx_dependencies(export_onnx: bool = True) -> dict[str, bool]:
    pkgs = ["torch", "onnxruntime", "datasets", "jiwer"]
    if export_onnx:
        pkgs.append("onnx")
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in pkgs}


def prepare_onnx_ocr_training(
    config: TrainOnnxOCRConfig,
    packs_dir: Path,
) -> dict[str, Any]:
    """Validate dataset & pack for ONNX OCR training and build a reproducible run plan."""
    validate_pack_id(config.pack_id)
    pack = load_pack(safe_resolve_under(packs_dir, config.pack_id))
    raw_path = Path(config.dataset_path).resolve()
    if raw_path.is_dir():
        try:
            resolved_jsonl = _resolve_ocr_jsonl(raw_path)
            dataset_exists = True
        except FileNotFoundError:
            resolved_jsonl = raw_path
            dataset_exists = False
    else:
        resolved_jsonl = raw_path
        dataset_exists = resolved_jsonl.is_file()

    deps = check_train_onnx_dependencies(export_onnx=config.export_onnx)
    missing = [name for name, ok in deps.items() if not ok]

    sample_count = 0
    if dataset_exists:
        try:
            with resolved_jsonl.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        img_val = obj.get("image")
                        txt_val = obj.get("text")
                        has_img = isinstance(img_val, str) and bool(img_val.strip())
                        has_txt = txt_val is not None and bool(str(txt_val).strip())
                        if has_img and has_txt:
                            sample_count += 1
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid JSONL dataset '{resolved_jsonl}': {exc}") from exc

    return {
        "stage": "train_onnx_ocr",
        "pack_id": pack.pack_id,
        "charset_size": len(pack.manifest.script.charset),
        "dataset_path": str(resolved_jsonl),
        "dataset_exists": dataset_exists,
        "sample_count": sample_count,
        "output_dir": str(Path(config.output_dir).resolve()),
        "dependencies": deps,
        "missing_dependencies": missing,
        "ready": dataset_exists and sample_count > 0 and len(missing) == 0,
        "install_hint": "pip install 'im-translator[onnx,vlm,train]'" if missing else "",
        "config": config.model_dump(mode="json"),
    }


def _resolve_ocr_jsonl(dataset_path: str | Path) -> Path:
    p = Path(dataset_path)
    if p.is_file():
        return p
    for name in ("train.jsonl", "labels.jsonl", "val.jsonl"):
        if (p / name).is_file():
            return p / name
    raise FileNotFoundError(f"Could not locate JSONL dataset file in '{p}'.")


def _ctc_required_frames(targets: list[int]) -> int:
    return len(targets) + sum(1 for a, b in itertools.pairwise(targets) if a == b)


def _load_ctc_samples(
    jsonl_path: Path,
    charset: str,
    case_sensitive: bool = True,
    max_time_steps: int | None = None,
) -> list[tuple[Path, str, list[int]]]:
    char_to_idx = {ch: i + 1 for i, ch in enumerate(charset)}
    base_dir = jsonl_path.parent
    samples: list[tuple[Path, str, list[int]]] = []
    try:
        lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid JSONL dataset '{jsonl_path}': {exc}") from exc

    for raw_line in lines:
        if not raw_line.strip():
            continue
        try:
            item = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL dataset '{jsonl_path}': {exc}") from exc
        if not isinstance(item, dict):
            continue
        img_rel = item.get("image")
        raw_text = item.get("text")
        text = "" if raw_text is None else str(raw_text).strip()
        if not img_rel or not isinstance(img_rel, str) or not img_rel.strip() or not text:
            continue
        img_path = Path(img_rel) if Path(img_rel).is_absolute() else (base_dir / img_rel)
        if not img_path.is_file():
            continue
        targets: list[int] = []
        for ch in text:
            idx = char_to_idx.get(ch)
            if idx is None and not case_sensitive:
                idx = char_to_idx.get(ch.lower())
                if idx is None:
                    idx = char_to_idx.get(ch.upper())
            if idx is not None:
                targets.append(idx)
        if max_time_steps is not None and max_time_steps > 0:
            while targets and _ctc_required_frames(targets) > max_time_steps:
                targets.pop()
        if not targets:
            continue
        norm_ref = "".join(charset[t - 1] for t in targets)
        samples.append((img_path, norm_ref if not case_sensitive else "".join(ch for ch in text if ch in char_to_idx)[:len(targets)], targets))
    if not samples:
        raise ValueError(f"No valid CTC samples matching pack charset found in '{jsonl_path}'.")
    return samples


def _build_tiny_crnn(num_classes: int) -> Any:
    from torch import nn

    class TinyCRNN(nn.Module):
        """Compact CNN + BiLSTM CTC recognizer compatible with dynamic-width ONNX export."""

        def __init__(self, n_classes: int) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d((2, 2)),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d((2, 2)),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d((2, 1)),
            )
            self.rnn = nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=True)
            self.head = nn.Linear(256, n_classes)

        def forward(self, x: Any) -> Any:
            feat = self.cnn(x).mean(dim=2).permute(0, 2, 1)  # (B, T, 128)
            seq_out, _ = self.rnn(feat)
            return self.head(seq_out)

    return TinyCRNN(num_classes)


def run_onnx_ocr_training(
    config: TrainOnnxOCRConfig,
    packs_dir: Path,
    val_dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Train a lightweight TinyCRNN CTC OCR model and optionally export `<pack_id>.onnx`."""
    validate_pack_id(config.pack_id)
    pack_dir = safe_resolve_under(packs_dir, config.pack_id)

    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for ONNX OCR training. Install with: pip install 'im-translator[vlm,train]'"
        ) from exc

    jiwer_mod: Any = None
    if val_dataset_path is not None:
        try:
            import jiwer as jiwer_mod
        except ImportError as exc:
            raise ImportError(
                "Package 'jiwer' is required for ONNX OCR validation metrics. "
                "Install with: pip install 'im-translator[train]'"
            ) from exc

    import numpy as np
    from PIL import Image

    from im_translator.recognition.onnx_ocr import OnnxOCRRecognizer

    pack = load_pack(pack_dir)
    charset = pack.manifest.script.charset
    if not charset:
        raise ValueError(f"Pack '{pack.pack_id}' has an empty script.charset.")

    case_sensitive = pack.manifest.script.case_sensitive
    max_time_steps = max(1, config.max_width // 4)

    train_jsonl = _resolve_ocr_jsonl(config.dataset_path)
    samples = _load_ctc_samples(
        train_jsonl,
        charset,
        case_sensitive=case_sensitive,
        max_time_steps=max_time_steps,
    )

    out_dir = Path(config.output_dir)
    if not out_dir.is_absolute():
        out_dir = (pack.path / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_tiny_crnn(num_classes=len(charset) + 1).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)

    preproc = OnnxOCRRecognizer(
        models_dir=out_dir,
        img_height=config.img_height,
        max_width=config.max_width,
    )

    rng = random.Random(42)
    t_start = time.time()
    loss_history: list[dict[str, float]] = []

    model.train()
    for epoch in range(config.epochs):
        indices = list(range(len(samples)))
        rng.shuffle(indices)
        epoch_loss = 0.0
        batches = 0

        for start in range(0, len(indices), config.batch_size):
            batch_idx = indices[start : start + config.batch_size]
            tensors: list[np.ndarray] = []
            target_seqs: list[int] = []
            target_lens: list[int] = []
            for idx in batch_idx:
                img_path, _, targets = samples[idx]
                with Image.open(img_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                tensors.append(preproc.preprocess_crop(rgb, channels=3, dynamic_width=False)[0])
                target_seqs.extend(targets)
                target_lens.append(len(targets))

            x_batch = torch.from_numpy(np.stack(tensors, axis=0)).to(device)
            y_targets = torch.tensor(target_seqs, dtype=torch.long, device=device)
            y_lens = torch.tensor(target_lens, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)  # (B, T, C)
            log_probs = torch.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (T, B, C)
            in_lens = torch.full((x_batch.shape[0],), logits.shape[1], dtype=torch.long, device=device)
            loss = criterion(log_probs, y_targets, in_lens, y_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss.detach().item())
            batches += 1

        avg_loss = epoch_loss / max(1, batches)
        loss_history.append({"epoch": float(epoch + 1), "loss": avg_loss})

    pt_path = out_dir / f"{pack.pack_id}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "charset": charset,
            "img_height": config.img_height,
            "max_width": config.max_width,
            "architecture": config.architecture,
        },
        pt_path,
    )

    onnx_path: Path | None = None
    if config.export_onnx:
        if importlib.util.find_spec("onnx") is None:
            raise ImportError(
                "Package 'onnx>=1.16' is required for ONNX export. "
                "Install with: pip install 'im-translator[onnx,train]' or set export_onnx=False."
            )
        onnx_path = out_dir / f"{pack.pack_id}.onnx"
        model_cpu = model.to("cpu").eval()
        dummy = torch.zeros(1, 3, config.img_height, config.max_width, dtype=torch.float32)
        torch.onnx.export(
            model_cpu,
            (dummy,),
            str(onnx_path),
            opset_version=17,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {3: "width"}, "logits": {1: "time"}},
            dynamo=False,
        )

    result: dict[str, Any] = {
        "stage": "train_onnx_ocr",
        "pack_id": pack.pack_id,
        "train_samples": len(samples),
        "epochs": config.epochs,
        "checkpoint_path": str(pt_path),
        "onnx_path": str(onnx_path) if onnx_path is not None else None,
        "train_seconds": round(time.time() - t_start, 2),
        "loss_history": loss_history,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
    }

    if val_dataset_path is not None:
        val_jsonl = _resolve_ocr_jsonl(val_dataset_path)
        val_samples = _load_ctc_samples(
            val_jsonl,
            charset,
            case_sensitive=case_sensitive,
            max_time_steps=max_time_steps,
        )
        model.eval()
        val_device = next(model.parameters()).device
        refs: list[str] = []
        preds: list[str] = []
        with torch.inference_mode():
            for img_path, ref_text, _ in val_samples:
                with Image.open(img_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                x = torch.from_numpy(preproc.preprocess_crop(rgb, channels=3, dynamic_width=False)).to(val_device)
                logits = model(x).cpu().numpy()
                pred_text, _ = OnnxOCRRecognizer.ctc_greedy_decode(logits, charset)
                refs.append(ref_text)
                preds.append(pred_text if pred_text else " ")
        result["validation"] = {
            "num_samples": len(val_samples),
            "cer": float(jiwer_mod.cer(refs, preds)),
            "wer": float(jiwer_mod.wer(refs, preds)),
        }

    return result
