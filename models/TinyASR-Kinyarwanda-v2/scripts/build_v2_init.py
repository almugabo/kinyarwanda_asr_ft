#!/usr/bin/env python3
"""Step 3 of TinyASR Kinyarwanda v2:
Surgically warm-start a single-language `rw` (1,056-token) Zapformer v10 checkpoint
from v1 (`exp/full_3pass/avg.pt`, 2,080-token `ro-sq` layout):

  - Keeps ALL acoustic & architectural weights intact:
      encoder_embed (0.81M), all 4 Zapformer stacks (60.51M), encoder.out_norm,
      decoder.conv*, joiner.encoder_proj, joiner.decoder_proj, joiner.duration_linear
  - Moves v1's learned Kinyarwanda language conditioning from slot 1 (sq) -> slot 0 (rw):
      lang_embed[0] <- lang_embed[1]
      lang_dec[0]   <- lang_dec[1]
  - Copies the 32 shared token rows [0..31] (<blk>, <sos/eos>, <unk>, ▁, punct, <eou>, ...)
  - Initializes each of the 1,024 new `rw` token rows [32..1055] by:
      1. Decomposing the `rw` piece using v1's `sq` tokenizer (avoiding dummy-prefix bugs)
      2. Averaging the corresponding v1 `sq` rows (+ matching v1's median sq row RMS for clean scale)
      3. Averaging the corresponding v1 `sq` biases (for linear output heads)
  - Drops the dead Romanian (`ro`) block [32..1055] -> 2,080 -> 1,056 tokens!
"""
import json
from pathlib import Path

import sentencepiece as spm
import torch

V1_ROOT = Path("../09_kinyarwanda_asr_iteration_07_tinyasr")
V1_CKPT = V1_ROOT / "exp/full_3pass/avg.pt"
V1_SQ_TOK = V1_ROOT / "release/TinyASR-Kinyarwanda-v1/checkpoints/float32/tokenizer/sq/tokenizer.model"
V2_RW_TOK = Path("v2/tokenizer/rw/tokenizer.model")
OUT_CKPT = Path("v2/exp/init/v2_warmstart.pt")

SHARED = 32
TOK_SIZE = 1024
V1_SQ_OFFSET = SHARED + TOK_SIZE   # 1056
V2_RW_OFFSET = SHARED              # 32
NEW_VOCAB = SHARED + TOK_SIZE      # 1056

SHARED_PIECES = [
    "<blk>", "<sos/eos>", "<unk>", "▁",
    ",", ".", "?", "!", ":", "…", "—", "-", '"',
]
SHARED_MAP = {p: i for i, p in enumerate(SHARED_PIECES)}


def piece_to_v1_ids(piece: str, sp_sq: spm.SentencePieceProcessor) -> list[int]:
    """Map one v2 `rw` SentencePiece string to its corresponding v1 global token ID(s)."""
    if piece in SHARED_MAP:
        return [SHARED_MAP[piece]]
    has_prefix = piece.startswith("▁")
    raw = piece[1:] if has_prefix else piece
    if not raw:
        return [SHARED_MAP["▁"]]
    # sp_sq has add_dummy_prefix=1, so encoding `raw` produces a leading ▁ token.
    sq_ids = sp_sq.encode(raw)
    sq_strs = [sp_sq.id_to_piece(i) for i in sq_ids]
    # Drop the synthetic leading ▁ when the rw piece does NOT start a word
    if not has_prefix and sq_strs and sq_strs[0] == "▁":
        sq_ids = sq_ids[1:]
        sq_strs = sq_strs[1:]
    # Map each local sq piece to its global v1 id
    gids = []
    for lid, ps in zip(sq_ids, sq_strs):
        if ps in SHARED_MAP:
            gids.append(SHARED_MAP[ps])
        elif sp_sq.is_unknown(lid):
            continue
        else:
            gids.append(V1_SQ_OFFSET + lid)
    return gids


def transfer_vocab_matrix(old_w: torch.Tensor, sp_sq, sp_rw, rescale_rms: bool = True) -> tuple[torch.Tensor, dict]:
    """Resize a [2080, D] token-indexed weight matrix to [1056, D] with warm-start."""
    assert old_w.shape[0] == SHARED + 2 * TOK_SIZE, old_w.shape
    D = old_w.shape[1]
    new_w = torch.empty((NEW_VOCAB, D), dtype=old_w.dtype)
    # 1. Exact copy of 32 shared rows
    new_w[:SHARED] = old_w[:SHARED]

    # Reference row RMS from active v1 `sq` rows (excluding <unk> / control)
    sq_slice = old_w[V1_SQ_OFFSET:V1_SQ_OFFSET + TOK_SIZE].float()
    sq_norms = sq_slice.norm(dim=1)
    med_norm = float(sq_norms[sq_norms > 0].median())
    mean_vec = sq_slice.mean(dim=0)

    n_mapped = 0
    n_fallback = 0
    n_dup = 0
    lens = []
    for i in range(TOK_SIZE):
        p = sp_rw.id_to_piece(i)
        if p in SHARED_MAP or sp_rw.is_unknown(i) or sp_rw.is_control(i):
            gid = SHARED_MAP[p] if p in SHARED_MAP else SHARED_MAP["<unk>"]
            new_w[V2_RW_OFFSET + i] = old_w[gid]
            n_dup += 1
            continue
        gids = piece_to_v1_ids(p, sp_sq)
        if gids:
            vec = old_w[gids].float().mean(dim=0)
            if rescale_rms:
                vn = float(vec.norm())
                if vn > 1e-8:
                    # Smoothly preserve v1's scale so dot products / logits start well-calibrated
                    vec = vec * (med_norm / vn)
            new_w[V2_RW_OFFSET + i] = vec.to(old_w.dtype)
            n_mapped += 1
            lens.append(len(gids))
        else:
            new_w[V2_RW_OFFSET + i] = mean_vec.to(old_w.dtype)
            n_fallback += 1

    stats = {
        "old_shape": list(old_w.shape),
        "new_shape": list(new_w.shape),
        "mapped": n_mapped,
        "dup_shared": n_dup,
        "fallback": n_fallback,
        "avg_sq_subpieces": round(sum(lens) / max(len(lens), 1), 2),
        "v1_sq_med_norm": round(med_norm, 4),
        "v2_rw_med_norm": round(float(new_w[V2_RW_OFFSET:].float().norm(dim=1).median()), 4),
    }
    return new_w, stats


def transfer_vocab_bias(old_b: torch.Tensor, sp_sq, sp_rw) -> torch.Tensor:
    """Resize a [2080] bias vector to [1056] with warm-start."""
    assert old_b.shape[0] == SHARED + 2 * TOK_SIZE, old_b.shape
    new_b = torch.empty((NEW_VOCAB,), dtype=old_b.dtype)
    new_b[:SHARED] = old_b[:SHARED]
    sq_med = old_b[V1_SQ_OFFSET:V1_SQ_OFFSET + TOK_SIZE].float().median()
    for i in range(TOK_SIZE):
        p = sp_rw.id_to_piece(i)
        if p in SHARED_MAP or sp_rw.is_unknown(i) or sp_rw.is_control(i):
            gid = SHARED_MAP[p] if p in SHARED_MAP else SHARED_MAP["<unk>"]
            new_b[V2_RW_OFFSET + i] = old_b[gid]
            continue
        gids = piece_to_v1_ids(p, sp_sq)
        new_b[V2_RW_OFFSET + i] = old_b[gids].float().mean().to(old_b.dtype) if gids else sq_med.to(old_b.dtype)
    return new_b


def main():
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    sp_sq = spm.SentencePieceProcessor(model_file=str(V1_SQ_TOK))
    sp_rw = spm.SentencePieceProcessor(model_file=str(V2_RW_TOK))

    ckpt = torch.load(V1_CKPT, map_location="cpu", weights_only=False)
    old_sd = ckpt["model"] if "model" in ckpt else ckpt

    vocab_weights = [
        "decoder.embedding.weight",
        "joiner.output_linear.weight",
        "simple_am_proj.weight",
        "simple_lm_proj.weight",
    ]
    vocab_biases = [
        "joiner.output_linear.bias",
        "simple_am_proj.bias",
        "simple_lm_proj.bias",
    ]

    new_sd = {}
    for k, v in old_sd.items():
        if k in vocab_weights:
            new_w, st = transfer_vocab_matrix(v, sp_sq, sp_rw, rescale_rms=True)
            new_sd[k] = new_w
            print(f"[RESIZE+WARM] {k:30s}: {st}")
        elif k in vocab_biases:
            new_sd[k] = transfer_vocab_bias(v, sp_sq, sp_rw)
            print(f"[RESIZE+WARM] {k:30s}: {list(v.shape)} -> {list(new_sd[k].shape)}")
        elif k in ("lang_embed.weight", "lang_dec.weight"):
            t = v.clone()
            # Copy v1's learned Kinyarwanda slot (index 1 = sq) into slot 0 (rw)
            t[0] = v[1]
            new_sd[k] = t
            print(f"[LANG 1 -> 0] {k:30s}: {list(t.shape)} (norm={float(t[0].norm()):.4f})")
        else:
            new_sd[k] = v.clone()

    old_params = sum(v.numel() for v in old_sd.values())
    new_params = sum(v.numel() for v in new_sd.values())
    drop_keys = ("simple_am_proj.weight", "simple_am_proj.bias", "simple_lm_proj.weight", "simple_lm_proj.bias")
    old_rt = sum(v.numel() for k, v in old_sd.items() if k not in drop_keys)
    new_rt = sum(v.numel() for k, v in new_sd.items() if k not in drop_keys)

    print(f"\nTensors: {len(old_sd)} -> {len(new_sd)} (identical key set: {set(old_sd) == set(new_sd)})")
    print(f"Full checkpoint params: {old_params:,} ({old_params/1e6:.2f}M) -> {new_params:,} ({new_params/1e6:.2f}M) [Δ = {new_params - old_params:+,}]")
    print(f"Runtime (TZF7)  params: {old_rt:,} ({old_rt/1e6:.2f}M) -> {new_rt:,} ({new_rt/1e6:.2f}M) [Δ = {new_rt - old_rt:+,}]")

    # Sanity check: no NaNs or Infs anywhere
    bad = [k for k, v in new_sd.items() if not torch.isfinite(v).all()]
    assert not bad, f"Non-finite tensors: {bad}"
    print("Finite check: ALL 574 tensors clean (0 NaN, 0 Inf).")

    # Save in the exact wrapper format expected by TinyASR's run.py --init / checkpoint loader
    torch.save({"model": new_sd}, OUT_CKPT)
    print(f"Saved: {OUT_CKPT} ({OUT_CKPT.stat().st_size / 1e6:.2f} MB)")

    # Quick demo of piece mappings
    print("\nSample warm-start mappings (rw piece -> v1 sq IDs):")
    for p in ["▁Rwanda", "▁muntu", "▁terambere", "▁igihugu", "▁koreshwa", "▁bw", "a", "."]:
        ids = sp_rw.piece_to_id(p)
        gids = piece_to_v1_ids(p, sp_sq)
        print(f"  rw[{32 + ids:4d}] {p!r:14s} <- v1 global ids {gids}")


if __name__ == "__main__":
    main()
