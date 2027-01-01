"""
Full fine-tune of Gemma 4 E2B on the whole training split of kinyarwanda_asr_clean_v1.

    .venv/bin/python train_full_ft.py --run-name ft_v1
    .venv/bin/python train_full_ft.py --run-name smoke --max-steps 30 --eval-steps 15 --max-train 2000   # quick check

If interrupted, run the same command again: it resumes from the last checkpoint.

Unlike iterations 03-04 (LoRA adapters), the model's own weights are trained. What is trained and what is
frozen (5.1 B parameters in total):

  trained  2.2 B  the 35 text decoder layers, the audio encoder and its projection into the text model
  frozen   2.9 B  the token embeddings (also the output layer, they are tied), the per-layer embeddings
                  and the vision encoder. Every token the model writes already has an embedding; with
                  only ~2.5 M words of transcripts, training 2.75 B embedding parameters would mostly
                  add memory and risk overfitting.

How it fits on one 24 GB GPU (RTX 4090):
  - weights in bf16 (10 GB) and bf16 gradients for the trained part (4.4 GB)
  - 8-bit AdamW from torchao (4.4 GB of optimizer state), with stochastic rounding so the small
    bf16 weight updates are not lost to rounding
  - gradient checkpointing
  - the loss is computed only on the transcript tokens: the model's normal forward pass would build
    logits for every position of the 262k-token vocabulary (several GB for 30 s clips)

Data: every `train` clip of up to MAX_AUDIO_SECONDS (no per-speaker cap unless --cv-hours-per-speaker).
Dev: two sets, both logged; the best checkpoint is chosen on eval_du_loss (same sets as model v1):
  du = the 398 Digital Umuganda dev clips used since iteration 03 (splits/dev.json)
  cv = 300 random Common Voice dev clips
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from torchao.optim import AdamW8bit
from transformers import (AutoProcessor, EarlyStoppingCallback, Gemma4ForConditionalGeneration, Trainer,
                          TrainingArguments)

from augment import Augmenter
from common import BASE_MODEL, DU_SOURCE, MAX_AUDIO_SECONDS, SPLITS_DIR, build_messages, decode_audio, load_splits

CV_DEV_SIZE = 300
SEED = 3407
# parameter names containing one of these are frozen ("embed_tokens" also covers embed_tokens_per_layer)
FROZEN = ("embed_tokens", "vision_tower", "embed_vision")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-train", type=int, default=None, help="limit training clips (debug)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-steps", type=int, default=1000)
    ap.add_argument("--save-limit", type=int, default=2, help="checkpoints kept (about 15 GB each)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cv-hours-per-speaker", type=float, default=0, help="cap Common Voice hours per speaker (0 = no cap)")
    ap.add_argument("--noise-dir", default=None, help="folder of music/noise audio for augmentation (e.g. MUSAN)")
    ap.add_argument("--no-augment", action="store_true")
    return ap.parse_args()


def select_train(train_ds, cv_hours_per_speaker):
    """Indices of the training clips: <= MAX_AUDIO_SECONDS, Common Voice optionally capped per speaker."""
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


def load_model():
    model = Gemma4ForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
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
    """Everything on the GPU except two frozen parts that stay in CPU memory (5 GB saved):
    the per-layer embeddings (a table lookup; only the looked-up rows are copied to the GPU)
    and the vision encoder (never used for audio)."""
    ple = model.model.language_model.embed_tokens_per_layer
    for module in (ple, model.model.vision_tower, model.model.embed_vision):
        module.cpu()
        module._apply = lambda fn, recurse=True, _m=module: _m  # later .to()/.cuda() calls (Trainer) leave it on the CPU
    lookup = ple.forward
    ple.forward = lambda input_ids: lookup(input_ids.cpu()).to(input_ids.device, non_blocking=True)
    model.cuda()


def checkpoint_audio_layers(model):
    """Gradient checkpointing for the audio encoder layers too (transformers only does it for the
    text decoder layers); without it a batch of 30 s clips keeps several GB of activations."""
    from torch.utils.checkpoint import checkpoint
    for layer in model.model.audio_tower.layers:
        def forward(*args, _f=layer.forward, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_f, *args, use_reentrant=False, **kwargs)
            return _f(*args, **kwargs)
        layer.forward = forward


def make_optimizer(model, lr):
    """8-bit AdamW; no weight decay on norms and other 1-D parameters."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": 0.01},
              {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
    return AdamW8bit(groups, lr=lr, bf16_stochastic_round=True)


class TranscriptLossTrainer(Trainer):
    """Cross-entropy on the transcript tokens only, without building logits for the other positions."""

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

    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = load_model()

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
    response_header = tok("<|turn>model\n", add_special_tokens=False)["input_ids"]

    def collate_fn(examples):
        texts, audios = [], []
        for ex in examples:
            audio = decode_audio(ex["audio"])
            if augment is not None and ex["split"] == "train":
                audio = augment(audio)
            texts.append(processor.apply_chat_template(build_messages(audio, ex["text"]), tokenize=False))
            audios.append(audio)
        batch = processor(text=texts, audio=audios, return_tensors="pt", padding=True)

        # learn only the transcript: mask the prompt, the audio and the padding
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        n = len(response_header)
        for i, ids in enumerate(batch["input_ids"].tolist()):
            start = next(j + n for j in range(len(ids) - n, -1, -1) if ids[j:j + n] == response_header)
            labels[i, :start] = -100
        batch["labels"] = labels
        return batch

    trainer = TranscriptLossTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=dev,
        data_collator=collate_fn,
        optimizers=(make_optimizer(model, args.lr), None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
        args=TrainingArguments(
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
            report_to="none",
            seed=SEED,
            remove_unused_columns=False,
            dataloader_num_workers=args.workers,
            dataloader_persistent_workers=True,
            dataloader_prefetch_factor=4,
        ),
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
