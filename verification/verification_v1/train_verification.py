"""Train an independent Verification checkpoint and report structured prediction metrics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import time

from common import (file_hash, parse_verification, read_jsonl, validate_rows, score, write_json, write_jsonl)
from model_assets import verify_model


def encode(rows, tokenizer):
    features = []
    lengths = {"max_input_tokens": 0, "max_target_tokens": 0}
    for row in rows:
        source = tokenizer(row["input_text"], truncation=False)
        target = tokenizer(text_target=row["target_text"], truncation=False)["input_ids"]
        if len(source["input_ids"]) > 512 or len(target) > 128:
            raise ValueError(f"token limit exceeded: {row['base_sample_id']}; no truncation allowed")
        if not target or target[-1] != tokenizer.eos_token_id:
            raise ValueError("target has no terminal EOS")
        features.append({"input_ids": source["input_ids"], "attention_mask": source["attention_mask"], "labels": target})
        lengths["max_input_tokens"] = max(lengths["max_input_tokens"], len(source["input_ids"]))
        lengths["max_target_tokens"] = max(lengths["max_target_tokens"], len(target))
    return features, lengths


def generate_metrics(model, tokenizer, rows, *, use_bf16):
    import torch
    device = next(model.parameters()).device
    was_training = model.training
    predictions = []
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    started = time.perf_counter()
    try:
        model.eval()
        # Preserve CPU/CUDA RNG states so added monitoring does not perturb training dropout.
        # Match the Trainer's inner Accelerate autocast and standalone reload inference.
        with torch.random.fork_rng(devices=devices), torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for row in rows:
                tokens = tokenizer(row["input_text"], return_tensors="pt", truncation=False)
                inputs = {key: tokens[key].to(device) for key in ("input_ids", "attention_mask")}
                ids = model.generate(**inputs, max_new_tokens=128, num_beams=1, do_sample=False)[0]
                raw = tokenizer.decode(ids, skip_special_tokens=True)
                parsed = parse_verification(raw, plan_length=len(row["candidate_plan"]))
                predictions.append({"base_sample_id": row["base_sample_id"], "environment_id": row["environment_id"],
                                    "verification_id": row["verification_id"],
                                    "target_text": row["target_text"], "raw_output": raw, "parsed": parsed,
                                    "grid": row["grid"], "candidate_plan": row["candidate_plan"],
                                    "category": row["category"], "expected_verification": row["expected_verification"],
                                    "generated_ids": ids.tolist()})
    finally:
        model.train(was_training)
    metrics = score(predictions)
    metrics["most_common_predictions"] = Counter(r["raw_output"] for r in predictions).most_common(5)
    metrics["inference_seconds"] = time.perf_counter() - started
    return metrics, predictions


def parameter_group(name):
    if "EncDecAttention" in name:
        return "cross_attention"
    if name.startswith("encoder."):
        return "encoder"
    if name.startswith("decoder."):
        return "decoder_other"
    return "shared_or_other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--expected-train-count", type=int, default=400)
    parser.add_argument("--expected-dev-count", type=int, default=20)
    parser.add_argument("--dev-dir", type=Path, help="Optional frozen Verification Dev50 extending the data directory's original Dev")
    parser.add_argument("--dev-file", type=Path, help="Optional standalone Verification Dev50 JSONL extending the original Dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--model", choices=("t5-base", "flan-t5-base"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--scheduler", choices=("constant", "linear"), default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=1)
    args = parser.parse_args()
    if args.dev_dir is not None and args.dev_file is not None:
        raise ValueError("choose only one of --dev-dir and --dev-file")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    if not math.isfinite(args.learning_rate) or not 0 < args.learning_rate <= 1e-3:
        raise ValueError("learning rate must be finite and in (0, 1e-3]")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("this comparison is single-process/single-GPU only")
    if args.batch_size < 1 or args.accumulation < 1:
        raise ValueError("batch size and accumulation must be positive")
    if not 0 <= args.warmup_ratio <= 0.2:
        raise ValueError("warmup ratio must be in [0, 0.2]")
    if args.scheduler == "constant" and args.warmup_ratio:
        raise ValueError("select linear scheduler to enable warmup")
    asset_manifest = verify_model(args.model_dir, args.model)
    preparation = json.loads((args.data_dir / "summary.json").read_text(encoding="utf-8"))
    for name, expected in preparation["file_sha256"].items():
        if file_hash(args.data_dir / name) != expected:
            raise ValueError(f"prepared data changed: {name}")
    train = read_jsonl(args.data_dir / "verification_train.jsonl")
    dev = read_jsonl(args.data_dir / "verification_dev.jsonl")
    monitor = train
    heldout = json.loads((args.data_dir / "heldout_environment_ids.json").read_text(encoding="utf-8"))
    if len(train) != args.expected_train_count or len(dev) != args.expected_dev_count:
        raise ValueError(f"expected Verification Train{args.expected_train_count} and Dev{args.expected_dev_count}")
    validate_rows(train, dev, heldout)
    expanded_dev = None
    if args.dev_dir is not None:
        expanded_dev = json.loads((args.dev_dir / "summary.json").read_text(encoding="utf-8"))
        for name, expected in expanded_dev["file_sha256"].items():
            if file_hash(args.dev_dir / name) != expected:
                raise ValueError(f"expanded Dev file changed: {name}")
        new_dev = read_jsonl(args.dev_dir / "verification_dev.jsonl")
        if (expanded_dev["task"] != "verification" or len(new_dev) != 50 or
                expanded_dev.get("original_count") != len(dev) or new_dev[:len(dev)] != dev):
            raise ValueError(f"expanded Dev50 does not preserve the original Dev{len(dev)}")
        allowed = set(json.loads((args.dev_dir / "dev_environment_ids.json").read_text(encoding="utf-8")))
        if any(r["environment_id"] not in allowed for r in new_dev):
            raise ValueError("expanded Dev environment outside frozen Dev")
        validate_rows(train, new_dev, heldout)
        dev = new_dev
    if args.dev_file is not None:
        new_dev = read_jsonl(args.dev_file)
        if len(new_dev) != 50 or new_dev[:len(dev)] != dev:
            raise ValueError(f"standalone Dev50 does not preserve the original Dev{len(dev)}")
        validate_rows(train, new_dev, heldout)
        expanded_dev = {"task": "verification", "source": str(args.dev_file),
                        "file_sha256": file_hash(args.dev_file), "original_count": len(dev),
                        "added_count": len(new_dev) - len(dev),
                        "environment_count": len({r["environment_id"] for r in new_dev})}
        dev = new_dev
    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments, set_seed
    if transformers.__version__ != "4.57.6" or torch.__version__.split("+")[0] != "2.9.1":
        raise RuntimeError("Use the original torch 2.9.1 / transformers 4.57.6 environment; do not upgrade for this script")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: submit the sbatch job instead of training on the login node")
    set_seed(42)
    # No checkpoint/resume CLI: each experiment starts from the identical base revision.
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True, use_safetensors=True)
    encoded_train, train_lengths = encode(train, tokenizer)
    encoded_dev, dev_lengths = encode(dev, tokenizer)
    args.output.mkdir(parents=True)
    training_args = TrainingArguments(
        output_dir=str(args.output / "trainer"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=8, gradient_accumulation_steps=args.accumulation,
        learning_rate=args.learning_rate, lr_scheduler_type=args.scheduler, warmup_steps=0, warmup_ratio=args.warmup_ratio,
        weight_decay=0.01, optim="adamw_torch", bf16=torch.cuda.is_bf16_supported(),
        seed=42, data_seed=42, logging_steps=1, logging_first_step=True,
        save_strategy="no", eval_strategy="epoch", report_to="none",
    )
    run = {"status": "initialized", "task": "verification", "model": asset_manifest["repo_id"], "revision": asset_manifest["revision"], "seed": 42,
           "model_assets": asset_manifest,
           "learning_rate": args.learning_rate, "scheduler": args.scheduler, "warmup_ratio": args.warmup_ratio,
           "batch_size": args.batch_size, "gradient_accumulation_steps": args.accumulation, "epochs_limit": args.epochs,
           "optimizer": "adamw_torch", "weight_decay": 0.01, "bf16": training_args.bf16,
           "train_count": len(train), "dev_count": len(dev), "monitor_train_count": len(monitor),
           "train_lengths": train_lengths, "dev_lengths": dev_lengths, "preparation": preparation,
           "expanded_dev": expanded_dev,
           "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "python": platform.python_version(),
           "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate", "tokenizers")},
           "code_sha256": {name: file_hash(Path(__file__).parent / name) for name in ("common.py", "prepare_data.py", "train_verification.py", "model_assets.py")},
           "model_config": model.config.to_dict(), "generation_config": model.generation_config.to_dict(),
           "decoding": {"num_beams": 1, "do_sample": False, "max_new_tokens": 128,
                        "precision": "bf16_autocast" if training_args.bf16 else "fp32"},
           "evaluation_note": "Compare structured outputs with frozen executor ground truth; parse failures remain errors"}
    write_json(args.output / "run_report.json", run)

    class Monitor(TrainerCallback):
        def __init__(self):
            self.before = {}
            self.gradient_groups = {}
            self.history = []
            self.best_key = None
            self.best_metrics = None
            self.last_step = None

        def on_train_begin(self, args_, state, control, model=None, optimizer=None, **kwargs):
            optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
            missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in optimizer_ids]
            if missing:
                raise RuntimeError(f"trainable parameters absent from actual optimizer: {missing}")
            self.before = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}

        def on_pre_optimizer_step(self, args_, state, control, model=None, **kwargs):
            if not self.before:
                return
            groups = defaultdict(lambda: {"with_gradient": 0, "nonzero_gradient": 0})
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        raise FloatingPointError(f"nonfinite first-step gradient: {name}")
                    group = groups[parameter_group(name)]
                    group["with_gradient"] += 1
                    group["nonzero_gradient"] += int(bool(p.grad.count_nonzero()))
            self.gradient_groups = dict(groups)

        def on_step_end(self, args_, state, control, model=None, **kwargs):
            if not self.before:
                return
            groups = defaultdict(lambda: {"tensors": 0, "changed_tensors": 0, "max_abs_delta": 0., "delta_l2_squared": 0.})
            for name, p in model.named_parameters():
                if name in self.before:
                    delta = p.detach().cpu().float() - self.before[name].float()
                    if not torch.isfinite(delta).all():
                        raise FloatingPointError(f"nonfinite updated parameter: {name}")
                    group = groups[parameter_group(name)]
                    maximum = delta.abs().max().item()
                    group["tensors"] += 1
                    group["changed_tensors"] += int(maximum > 0)
                    group["max_abs_delta"] = max(group["max_abs_delta"], maximum)
                    group["delta_l2_squared"] += delta.square().sum().item()
            write_json(args.output / "first_actual_update.json", {
                "step": state.global_step, "scope": "first update in this real Trainer run, not a separate optimizer",
                "gradient_groups_after_clipping": self.gradient_groups, "parameter_groups": dict(groups)})
            self.before.clear()

        def on_log(self, args_, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm", "eval_loss"):
                if name in (logs or {}) and not math.isfinite(float(logs[name])):
                    raise FloatingPointError(f"nonfinite {name} at step {state.global_step}")

        def on_evaluate(self, args_, state, control, model=None, metrics=None, **kwargs):
            if self.last_step == state.global_step:
                return
            self.last_step = state.global_step
            epoch_dir = args.output / f"epoch_{round(state.epoch):02d}_step_{state.global_step}"
            epoch_dir.mkdir()
            values = {"epoch": state.epoch, "step": state.global_step, "dev_loss": float(metrics["eval_loss"])}
            for split, rows in (("train_monitor", monitor), ("dev", dev)):
                values[split], predictions = generate_metrics(model, tokenizer, rows, use_bf16=training_args.bf16)
                write_jsonl(epoch_dir / f"{split}_predictions.jsonl", predictions)
            write_json(epoch_dir / "metrics.json", values)
            self.history.append(values)
            write_json(args.output / "epoch_metrics.json", self.history)
            print(json.dumps({"verification_monitor": values}, ensure_ascii=False), flush=True)
            # Dev-only selection; train monitor is diagnostic and never ranks checkpoints.
            key = (values["dev"]["validity_macro_f1"],
                   values["dev"]["joint_error_accuracy_on_invalid"],
                   values["dev"]["structured_exact_accuracy"], -values["dev_loss"])
            if self.best_key is None or key > self.best_key:
                self.best_key, self.best_metrics = key, values
                best = args.output / "checkpoint-best"
                model.save_pretrained(best)
                tokenizer.save_pretrained(best)
                write_json(best / "selection_metrics.json", values)

    monitor_callback = Monitor()
    trainer = Trainer(model=model, args=training_args, train_dataset=encoded_train, eval_dataset=encoded_dev,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model), processing_class=tokenizer,
                      callbacks=[monitor_callback])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    run["training_and_epoch_monitor_seconds"] = time.perf_counter() - started
    run["training_and_monitor_peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    run["completed_steps"], run["completed_epochs"] = trainer.state.global_step, trainer.state.epoch
    write_json(args.output / "train_log.json", {"metrics": result.metrics, "history": trainer.state.log_history})
    final_dir = args.output / "checkpoint-final"
    model.eval()
    probe = tokenizer(dev[0]["input_text"], return_tensors="pt", truncation=False).to(model.device)
    probe = {key: probe[key] for key in ("input_ids", "attention_mask")}
    labels = tokenizer(text_target=dev[0]["target_text"], return_tensors="pt")["input_ids"].to(model.device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=training_args.bf16):
        pre_save_logits = model(**probe, labels=labels).logits.float().cpu()
        pre_save_ids = model.generate(**probe, max_new_tokens=128, num_beams=1, do_sample=False).cpu()
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(final_dir)
    del trainer, model
    torch.cuda.empty_cache()
    reloaded = AutoModelForSeq2SeqLM.from_pretrained(final_dir, local_files_only=True).cuda().eval()
    reloaded_tok = AutoTokenizer.from_pretrained(final_dir, local_files_only=True)
    probe_after = reloaded_tok(dev[0]["input_text"], return_tensors="pt", truncation=False).to(reloaded.device)
    probe_after = {key: probe_after[key] for key in ("input_ids", "attention_mask")}
    labels_after = reloaded_tok(text_target=dev[0]["target_text"], return_tensors="pt")["input_ids"].to(reloaded.device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=training_args.bf16):
        post_save_logits = reloaded(**probe_after, labels=labels_after).logits.float().cpu()
        post_save_ids = reloaded.generate(**probe_after, max_new_tokens=128, num_beams=1, do_sample=False).cpu()
    same_shape = pre_save_logits.shape == post_save_logits.shape
    roundtrip = {"sample_id": dev[0]["base_sample_id"], "precision": run["decoding"]["precision"],
                 "tokenizer_ids_equal": all(torch.equal(probe[k], probe_after[k]) for k in probe) and torch.equal(labels, labels_after),
                 "logits_close": same_shape and bool(torch.allclose(pre_save_logits, post_save_logits, atol=1e-5, rtol=1e-5)),
                 "max_abs_logit_delta": (pre_save_logits - post_save_logits).abs().max().item() if same_shape else None,
                 "generation_ids_equal": torch.equal(pre_save_ids, post_save_ids)}
    write_json(args.output / "save_reload_check.json", roundtrip)
    if not all(roundtrip[k] for k in ("tokenizer_ids_equal", "logits_close", "generation_ids_equal")):
        raise RuntimeError("save/reload mismatch; inspect save_reload_check.json")
    run["final_metrics"] = {}
    for split, rows in (("train", train), ("dev", dev)):
        run["final_metrics"][split], predictions = generate_metrics(reloaded, reloaded_tok, rows, use_bf16=training_args.bf16)
        write_jsonl(args.output / f"{split}_predictions.jsonl", predictions)
    run.update(status="complete", checkpoint=str(final_dir), final_predictions_checkpoint="checkpoint-final",
               dev_selected_checkpoint=str(args.output / "checkpoint-best"), best_metrics=monitor_callback.best_metrics,
               save_reload_check=roundtrip)
    write_json(args.output / "run_report.json", run)
    print(f"Completed: {args.output / 'run_report.json'}", flush=True)


if __name__ == "__main__":
    main()
