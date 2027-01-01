"""Full ASR fine-tune of Kinyarwanda-CPT Gemma 4 E2B on kinyarwanda_asr_clean_v1.

Faithful mirror of iteration 05 (`07_kinyarwanda_asr_iteration_05_full_finetune`)
starting from `gemma4-e2b-3b-kinyarwanda-cpt-v1` (64k vocab, 3.04B total / 1.99B
effective text) instead of `unsloth/gemma-4-E2B-it` (262k vocab, 5.12B total).

Trained / frozen:
  trained  2.18 B  35 text decoder layers, 12 audio encoder layers, audio->text projection
  frozen   0.86 B  compacted embed_tokens (98.3M, tied), PLE table (573.4M), vision tower (168.5M)

Usage:
    python train_full_ft.py --run-name smoke --max-steps 35 --eval-steps 15 --max-train 2000
    python train_full_ft.py --run-name cpt_asr_v1 --tracker trackio
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from torchao.optim import AdamW8bit
from transformers import (
    EarlyStoppingCallback,
    Gemma4ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from augment import Augmenter
from common import (
    BASE_MODEL,
    DU_SOURCE,
    MAX_AUDIO_SECONDS,
    SPLITS_DIR,
    build_messages,
    decode_audio,
    load_processor,
    load_splits,
)

CV_DEV_SIZE = 300
SEED = 3407
# Frozen modules ("embed_tokens" also covers embed_tokens_per_layer).
FROZEN = ("embed_tokens", "vision_tower", "embed_vision")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-train", type=int, default=None, help="limit training clips (debug)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-steps", type=int, default=1000)
    ap.add_argument("--save-limit", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cv-hours-per-speaker", type=float, default=0)
    ap.add_argument("--noise-dir", default=None)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--tracker", choices=["none", "trackio"], default="none")
    ap.add_argument("--trackio-project", default="kinyarwanda-asr")
    return ap.parse_args()


def select_train(train_ds, cv_hours_per_speaker):
    m = train_ds.select_columns(["source", "speaker_id", "duration"]).to_pandas()
    m = m[m["duration"] <= MAX_AUDIO_SECONDS]
    du = m[m["source"] == DU_SOURCE]
    cv = m[m["source"] != DU_SOURCE]
    if cv_hours_per_speaker:
        cv = cv.sample(frac=1, random_state=SEED)
        cv = cv[cv.groupby("speaker_id")["duration"].cumsum() <= cv_hours_per_speaker * 3600]
    print(f"train: {len(du):,} DU clips ({du.duration.sum() / 3600:,.0f} h) + {len(cv):,} CV clips "
          f"({cv.duration.sum() / 3600:,.0f} h, {cv.speaker_id.nunique()} speakers)")
    return sorted(du.index.tolist() + cv.index.tolist())


def select_dev(dev_ds):
    m = dev_ds.select_columns(["id", "source"]).to_pandas()
    du_ids = {"du_" + i for i in json.loads((SPLITS_DIR / "dev.json").read_text())}
    du = m.index[m["id"].isin(du_ids)].tolist()
    cv = m[m["source"] != DU_SOURCE].sample(CV_DEV_SIZE, random_state=SEED).index.tolist()
    return {"du": dev_ds.select(du), "cv": dev_ds.select(sorted(cv))}


def load_model(base_model: str):
    model = Gemma4ForConditionalGeneration.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    n_train = n_frozen = 0
    for name, p in model.named_parameters():
        p.requires_grad = not any(f in name for f in FROZEN)
        if p.requires_grad:
            n_train += p.numel()
        else:
            n_frozen += p.numel()
    print(f"parameters: {n_train / 1e9:.2f} B trained, {n_frozen / 1e9:.2f} B frozen")
    place_on_gpu(model)
    checkpoint_audio_layers(model)
    return model


def place_on_gpu(model):
    """Keep frozen PLE table (1.15 GB) and vision encoder (0.34 GB) on CPU."""
    ple = model.model.language_model.embed_tokens_per_layer
    for module in (ple, model.model.vision_tower, model.model.embed_vision):
        module.cpu()
        module._apply = lambda fn, recurse=True, _m=module: _m
    lookup = ple.forward
    ple.forward = lambda input_ids: lookup(input_ids.cpu()).to(input_ids.device, non_blocking=True)
    model.cuda()


def checkpoint_audio_layers(model):
    from torch.utils.checkpoint import checkpoint

    for layer in model.model.audio_tower.layers:
        def forward(*args, _f=layer.forward, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_f, *args, use_reentrant=False, **kwargs)
            return _f(*args, **kwargs)
        layer.forward = forward


def make_optimizer(model, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": 0.01},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    return AdamW8bit(groups, lr=lr, bf16_stochastic_round=True)


class TranscriptLossTrainer(Trainer):
    """Cross-entropy on transcript tokens only (avoids full [B, S, V] logit buffer)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        m = self.accelerator.unwrap_model(model)
        hidden = m.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        targets = labels[:, 1:]
        keep = targets != -100
        logits = m.lm_head(hidden[:, :-1][keep]).float()
        cap = m.config.get_text_config().final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        loss = F.cross_entropy(logits, targets[keep])
        return (loss, (loss,)) if return_outputs else loss


def main():
    args = parse_args()
    out = os.path.join(args.out_dir, args.run_name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    processor = load_processor(args.base_model)
    model = load_model(args.base_model)

    data = load_splits("train", "dev")
    train_ds = data["train"].select(select_train(data["train"], args.cv_hours_per_speaker))
    if args.max_train:
        train_ds = train_ds.shuffle(seed=1).select(range(args.max_train))
    dev = select_dev(data["dev"])
    print(f"train clips: {len(train_ds):,}  dev clips: " + ", ".join(f"{k} {len(v)}" for k, v in dev.items()))

    augment = None if args.no_augment else Augmenter(args.noise_dir)
    if augment:
        print(f"augmentation on; noise files: {len(augment.noise_files) or 'none (synthetic noise only)'}")

    tok = processor.tokenizer
    tok.padding_side = "right"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    eot_id = tok.convert_tokens_to_ids("<turn|>")
    nl_ids = tok.encode("\n", add_special_tokens=False)
    print(f"eot_id: {eot_id} | nl_ids: {nl_ids} | audio_token_id: {model.config.audio_token_id} | vocab: {len(tok):,}")

    def collate_fn(examples):
        # Tokenize prompt (add_generation_prompt=True) and transcript SEPARATELY so that
        # our 64k Metaspace tokenizer never merges `\n` after `<|turn>model` into the first
        # transcript word (which would mismatch inference prompt boundaries).
        prompt_texts, target_ids_list, audios = [], [], []
        for ex in examples:
            audio = decode_audio(ex["audio"])
            if augment is not None and ex["split"] == "train":
                audio = augment(audio)
            prompt_texts.append(
                processor.apply_chat_template(build_messages(audio), tokenize=False, add_generation_prompt=True)
            )
            t_ids = tok(ex["text"].strip(), add_special_tokens=False)["input_ids"] + [eot_id] + nl_ids
            target_ids_list.append(t_ids)
            audios.append(audio)

        p_batch = processor(text=prompt_texts, audio=audios, return_tensors="pt", padding=True)
        has_mm_types = "mm_token_type_ids" in p_batch

        full_ids, full_masks, full_labels, full_mm = [], [], [], []
        for i, t_ids in enumerate(target_ids_list):
            valid_len = int(p_batch["attention_mask"][i].sum().item())
            p_ids = p_batch["input_ids"][i, :valid_len].tolist()
            seq = p_ids + t_ids
            full_ids.append(seq)
            full_masks.append([1] * len(seq))
            full_labels.append([-100] * valid_len + t_ids)
            if has_mm_types:
                p_mm = p_batch["mm_token_type_ids"][i, :valid_len].tolist()
                full_mm.append(p_mm + [0] * len(t_ids))

        max_len = max(len(s) for s in full_ids)
        for i in range(len(full_ids)):
            pad_n = max_len - len(full_ids[i])
            if pad_n:
                full_ids[i].extend([pad_id] * pad_n)
                full_masks[i].extend([0] * pad_n)
                full_labels[i].extend([-100] * pad_n)
                if has_mm_types:
                    full_mm[i].extend([0] * pad_n)

        batch = {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "attention_mask": torch.tensor(full_masks, dtype=torch.long),
            "labels": torch.tensor(full_labels, dtype=torch.long),
            "input_features": p_batch["input_features"],
            "input_features_mask": p_batch["input_features_mask"],
        }
        if has_mm_types:
            batch["mm_token_type_ids"] = torch.tensor(full_mm, dtype=torch.long)
        return batch

    train_kwargs = dict(
        output_dir=out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.02,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=args.save_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_du_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        train_sampling_strategy="group_by_length",
        length_column_name="duration",
        report_to=args.tracker,
        run_name=args.run_name,
        seed=SEED,
        remove_unused_columns=False,
        dataloader_num_workers=args.workers,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=4,
    )
    if args.tracker == "trackio":
        train_kwargs["project"] = args.trackio_project
        train_kwargs["trackio_static_space_id"] = False

    trainer = TranscriptLossTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=dev,
        data_collator=collate_fn,
        optimizers=(make_optimizer(model, args.lr), None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
        args=TrainingArguments(**train_kwargs),
    )
    has_ckpt = any(d.startswith("checkpoint-") for d in os.listdir(out))
    if has_ckpt:
        print("resuming from the last checkpoint")
    stats = trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    print(stats.metrics)
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    final = os.path.join(out, "model")
    trainer.save_model(final)
    processor.save_pretrained(final)
    print(f"saved the best model (bf16) to {final}")


if __name__ == "__main__":
    main()
