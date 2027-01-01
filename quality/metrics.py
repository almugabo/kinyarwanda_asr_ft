"""
ASR metrics for Kinyarwanda with punctuation and casing.

We report two families of scores:

  raw   : WER / CER on the text exactly as produced (case + punctuation count)
          -> what a user actually sees
  norm  : WER / CER after normalisation (lowercase, no punctuation,
          unified apostrophes) -> does the model hear the words correctly

plus two formatting scores computed on words that match after normalisation:

  punct_f1    : F1 of punctuation marks attached to the end of words
  case_err    : share of matched words whose first-letter casing differs
"""
import difflib

import jiwer
import regex as re

PUNCT_MARKS = set(",.?!;:")
APOSTROPHES = "’‘`´ʼ"


def unify_apostrophes(text: str) -> str:
    for a in APOSTROPHES:
        text = text.replace(a, "'")
    return text


def clean_spaces(text: str) -> str:
    """Collapse whitespace and remove spaces before punctuation (' ,' -> ',')."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.?!;:])", r"\1", text)
    return text


def normalize(text: str) -> str:
    text = unify_apostrophes(text).lower()
    text = re.sub(r"[^\p{L}\p{N}'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _words_with_format(text: str):
    """Split into (normalised_word, is_capitalised, trailing_punct) triples."""
    out = []
    for tok in clean_spaces(unify_apostrophes(text)).split(" "):
        word = normalize(tok)
        if not word:
            continue
        trailing = "".join(c for c in tok[::-1] if c in PUNCT_MARKS)[:1]
        letters = re.sub(r"[^\p{L}]", "", tok)
        out.append((word, bool(letters) and letters[0].isupper(), trailing))
    return out


def format_counts(ref: str, hyp: str):
    """Counts for punctuation F1 and casing errors on aligned, matching words."""
    r, h = _words_with_format(ref), _words_with_format(hyp)
    sm = difflib.SequenceMatcher(a=[w for w, _, _ in r], b=[w for w, _, _ in h], autojunk=False)
    c = dict(p_tp=0, p_fp=0, p_fn=0, case_n=0, case_err=0)
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            (_, rc, rp), (_, hc, hp) = r[block.a + k], h[block.b + k]
            c["case_n"] += 1
            c["case_err"] += int(rc != hc)
            if rp and hp == rp:
                c["p_tp"] += 1
            else:
                c["p_fn"] += int(bool(rp))
                c["p_fp"] += int(bool(hp))
    return c


def compute_metrics(refs, hyps):
    refs_raw = [clean_spaces(unify_apostrophes(t)) for t in refs]
    hyps_raw = [clean_spaces(unify_apostrophes(t)) or "<empty>" for t in hyps]
    refs_n = [normalize(t) for t in refs]
    hyps_n = [normalize(t) or "<empty>" for t in hyps]

    tot = dict(p_tp=0, p_fp=0, p_fn=0, case_n=0, case_err=0)
    for r, h in zip(refs, hyps):
        for k, v in format_counts(r, h).items():
            tot[k] += v
    prec = tot["p_tp"] / max(tot["p_tp"] + tot["p_fp"], 1)
    rec = tot["p_tp"] / max(tot["p_tp"] + tot["p_fn"], 1)

    return {
        "n": len(refs),
        "wer_raw": jiwer.wer(refs_raw, hyps_raw),
        "cer_raw": jiwer.cer(refs_raw, hyps_raw),
        "wer_norm": jiwer.wer(refs_n, hyps_n),
        "cer_norm": jiwer.cer(refs_n, hyps_n),
        "punct_precision": prec,
        "punct_recall": rec,
        "punct_f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "case_err": tot["case_err"] / max(tot["case_n"], 1),
    }


def per_utterance(ref: str, hyp: str):
    return {
        "wer_raw": jiwer.wer(clean_spaces(unify_apostrophes(ref)), clean_spaces(unify_apostrophes(hyp)) or "<empty>"),
        "wer_norm": jiwer.wer(normalize(ref), normalize(hyp) or "<empty>"),
        "cer_norm": jiwer.cer(normalize(ref), normalize(hyp) or "<empty>"),
    }
