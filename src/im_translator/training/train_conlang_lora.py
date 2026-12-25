"""Optional Conlang Text LoRA (`[Conlang] -> EN`) training planner and QLoRA SFT trainer."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from im_translator.core.pack_loader import load_pack
from im_translator.core.paths import safe_resolve_under, validate_pack_id
from im_translator.training.schemas import TrainConlangLoRAConfig
from im_translator.translation.rag import GlossaryRAG


def check_conlang_train_dependencies() -> dict[str, bool]:
    pkgs = ("torch", "transformers", "peft", "accelerate", "datasets")
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in pkgs}


def prepare_conlang_lora_training(
    config: TrainConlangLoRAConfig,
    packs_dir: Path,
) -> dict[str, Any]:
    """Validate parallel `conlang_lora.jsonl` dataset and build training summary."""
    validate_pack_id(config.pack_id)
    pack = load_pack(safe_resolve_under(packs_dir, config.pack_id))
    jsonl_path = Path(config.dataset_jsonl).resolve()
    deps = check_conlang_train_dependencies()
    missing = [name for name, ok in deps.items() if not ok]

    dataset_exists = jsonl_path.is_file()
    valid_pairs = 0
    if dataset_exists:
        try:
            with jsonl_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        src_val = obj.get("source")
                        en_val = obj.get("en")
                        if (
                            src_val is not None
                            and bool(str(src_val).strip())
                            and en_val is not None
                            and bool(str(en_val).strip())
                        ):
                            valid_pairs += 1
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid JSONL dataset '{jsonl_path}': {exc}") from exc

    recommendation = (
        "Dataset < 500 pairs: prefer GlossaryRAG + grammar.md without LoRA training."
        if valid_pairs < 500
        else "Dataset size suitable for Conlang Text LoRA + GlossaryRAG overlay."
    )

    return {
        "stage": "train_conlang_lora",
        "pack_id": pack.pack_id,
        "base_model": config.base_model,
        "dataset_jsonl": str(jsonl_path),
        "dataset_exists": dataset_exists,
        "valid_pairs": valid_pairs,
        "recommendation": recommendation,
        "output_dir": str(Path(config.output_dir).resolve()),
        "dependencies": deps,
        "missing_dependencies": missing,
        "ready": dataset_exists and valid_pairs > 0 and len(missing) == 0,
        "install_hint": "pip install 'im-translator[vlm,train]'" if missing else "",
        "config": config.model_dump(mode="json"),
    }


def _load_parallel_pairs(jsonl_path: Path) -> list[dict[str, str]]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Conlang parallel JSONL dataset not found: '{jsonl_path}'.")
    pairs: list[dict[str, str]] = []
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
        src_val = item.get("source")
        en_val = item.get("en")
        src = "" if src_val is None else str(src_val).strip()
        en = "" if en_val is None else str(en_val).strip()
        if src and en:
            pairs.append({"source": src, "en": en})
    if not pairs:
        raise ValueError(f"No valid (source, en) pairs found in '{jsonl_path}'.")
    return pairs


def run_conlang_lora_training(
    config: TrainConlangLoRAConfig,
    packs_dir: Path,
) -> dict[str, Any]:
    """Run QLoRA causal-LM SFT (`[Source] -> EN`) formatted via `GlossaryRAG`."""
    import gc

    validate_pack_id(config.pack_id)
    pack_dir = safe_resolve_under(packs_dir, config.pack_id)

    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            get_cosine_schedule_with_warmup,
        )
    except ImportError as exc:
        raise ImportError(
            "Conlang LoRA training requires PyTorch, Transformers, and PEFT. "
            "Install with: pip install 'im-translator[vlm,train]'"
        ) from exc

    pack = load_pack(pack_dir)
    rag = GlossaryRAG.from_pack(pack)
    pairs = _load_parallel_pairs(Path(config.dataset_jsonl).resolve())

    out_dir = Path(config.output_dir)
    if not out_dir.is_absolute():
        out_dir = (pack.path / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    has_bnb = importlib.util.find_spec("bitsandbytes") is not None
    bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else torch.float32)
    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        if (config.load_in_4bit and use_cuda and has_bnb)
        else None
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(config.base_model, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def _load_lm(local_only: bool) -> Any:
        kw: dict[str, Any] = {
            "device_map": "auto" if use_cuda else None,
            "quantization_config": bnb_config,
        }
        if local_only:
            kw["local_files_only"] = True
        try:
            return AutoModelForCausalLM.from_pretrained(config.base_model, dtype=dtype, **kw)
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(config.base_model, torch_dtype=dtype, **kw)

    try:
        model = _load_lm(local_only=True)
    except OSError:
        model = _load_lm(local_only=False)
    model.config.use_cache = False

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        for p in model.parameters():
            p.requires_grad = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if use_cuda and has_bnb:
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(trainable_params, lr=config.learning_rate, weight_decay=0.01)
        except Exception:  # noqa: BLE001
            optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=0.01)

    steps_per_epoch = max(1, math.ceil(len(pairs) / config.batch_size / config.gradient_accumulation_steps))
    total_opt_steps = steps_per_epoch * config.epochs
    warmup_steps = min(30, max(2, total_opt_steps // 10))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    def _collate(batch_pairs: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        prompt_texts: list[str] = []
        full_texts: list[str] = []
        for pair in batch_pairs:
            msgs, _ = rag.build_to_en_messages(pair["source"])
            full_msgs = msgs + [{"role": "assistant", "content": pair["en"]}]
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                p_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                f_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            else:
                p_txt = f"{msgs[0]['content']}\n\n{msgs[1]['content']}\n\nAssistant: "
                f_txt = f"{p_txt}{pair['en']}{tokenizer.eos_token or ''}"
            prompt_texts.append(p_txt)
            full_texts.append(f_txt)

        enc = tokenizer(full_texts, padding=True, truncation=True, max_length=2048, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for i, p_txt in enumerate(prompt_texts):
            p_ids = tokenizer(p_txt, truncation=True, max_length=2048, return_tensors="pt")["input_ids"]
            labels[i, : p_ids.shape[1]] = -100
        enc["labels"] = labels
        return enc

    rng = random.Random(42)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_loss = 0.0
    accum_count = 0
    loss_history: list[dict[str, float]] = []
    t_start = time.time()

    for epoch in range(max(1, config.epochs)):
        indices = list(range(len(pairs)))
        rng.shuffle(indices)
        for start in range(0, len(indices), config.batch_size):
            batch_items = [pairs[j] for j in indices[start : start + config.batch_size]]
            batch_enc = {k: v.to(model.device) for k, v in _collate(batch_items).items()}
            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_cuda):
                out = model(**batch_enc)
                raw_loss = out.loss
                loss = raw_loss / config.gradient_accumulation_steps
            loss.backward()
            accum_loss += float(raw_loss.detach().item())
            accum_count += 1

            if accum_count >= config.gradient_accumulation_steps or (start + config.batch_size >= len(indices)):
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                loss_history.append({"step": float(opt_step), "loss": accum_loss / max(1, accum_count)})
                accum_loss = 0.0
                accum_count = 0

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    del model, optimizer, scheduler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "stage": "train_conlang_lora",
        "pack_id": pack.pack_id,
        "base_model": config.base_model,
        "output_dir": str(out_dir),
        "train_pairs": len(pairs),
        "optimizer_steps": opt_step,
        "train_seconds": round(time.time() - t_start, 2),
        "loss_history": loss_history,
        "final_train_loss": loss_history[-1]["loss"] if loss_history else None,
    }
