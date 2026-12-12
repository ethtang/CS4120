# Score a trained RoBERTa model on its test split and save per-review spoiler probabilities

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import roberta as T

from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Data files and run settings, matching roberta_train.sh
DATA = dict(
    movie=dict(path=ROOT / "data/IMDB_reviews.json", text_col="review_text", label_col="is_spoiler", item_col="movie_id"),
    book=dict(path=ROOT / "data/goodreads_reviews_spoiler.json.gz", text_col="review_sentences", label_col="has_spoiler", item_col="book_id"),
)
MODES = {"test": dict(max_per_domain=2000, max_len=256, tag="test_2K"),
         "full": dict(max_per_domain=200000, max_len=512, tag="full_200K")}
SEED = 42


# Rebuild the exact train/val/test split that roberta.py used
def rebuild_split(max_per_domain):
    frames = [T.load_file(str(c["path"]), d, c["text_col"], c["label_col"], c["item_col"])
              for d, c in (("movie", DATA["movie"]), ("book", DATA["book"]))]
    frames = [f.sample(n=min(len(f), max_per_domain), random_state=SEED) for f in frames]
    df = pd.concat(frames, ignore_index=True)
    if "item_id" in df.columns:
        no_id = df["item_id"].isna()
        df.loc[no_id, "item_id"] = "review_" + df.index[no_id].astype(str)
    df = df.sample(frac=1, random_state=SEED)
    return dict(zip(("train", "val", "test"), T.split(df, SEED)))


# Stop if the rebuilt split's sizes and spoiler rates differ from the training log
def check_against_log(parts, log_path):
    txt = Path(log_path).read_text(errors="replace")
    for name, part in parts.items():
        m = re.search(rf"^{name}\s+n=(\d+) spoiler rate=([\d.]+)", txt, re.M)
        if not m:
            raise SystemExit(f"{log_path}: no '{name} n=...' line to check the split against")
        n, rate = int(m.group(1)), float(m.group(2))
        if len(part) != n or abs(part.label.mean() - rate) > 5e-4:
            raise SystemExit(f"rebuilt {name} split (n={len(part)}, rate={part.label.mean():.3f}) "
                             f"does not match the log (n={n}, rate={rate:.3f})")
        print(f"  {name}: n={n} spoiler rate={rate:.3f}  matches log")


# Return the spoiler probability and token count for every review
@torch.no_grad()
def score(model, tok, df, max_len, device, batch):
    enc = T.make_tokenize_fn(tok, max_len)({"domain": df["domain"].tolist(), "text": df["text"].tolist()})
    ids = enc["input_ids"]
    order = np.argsort([len(x) for x in ids])
    probs = np.empty(len(ids), dtype=np.float32)
    pad = tok.pad_token_id
    t0 = time.time()
    for b, start in enumerate(range(0, len(ids), batch)):
        idx = order[start:start + batch]
        L = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(ids[i])] = torch.tensor(ids[i]); att[r, :len(ids[i])] = 1
        logits = model(input_ids=x.to(device), attention_mask=att.to(device)).logits.float()
        probs[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        if b % 50 == 0:
            done = start + len(idx); rate = done / (time.time() - t0 + 1e-9)
            print(f"    {done}/{len(ids)}  {rate:.0f} reviews/s  ~{(len(ids) - done) / rate / 60:.1f} min left", flush=True)
    return probs, np.array([len(x) for x in ids])


# Rebuild the split, score it with the saved model, and write the predictions CSV
def main():
    # Read command-line options
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("--splits", default="test", help="comma-separated: val,test")
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    run = ROOT / "runs" / a.mode; cfg = MODES[a.mode]

    # Rebuild the split and confirm it matches training
    print("rebuilding split...")
    parts = rebuild_split(cfg["max_per_domain"])
    check_against_log(parts, run / "train.log")

    # Load the trained model on the fastest available device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(run / "final")
    model = AutoModelForSequenceClassification.from_pretrained(run / "final").to(device).eval()
    print(f"device: {device}")

    # Score each split and save the predictions
    out = []
    for split in a.splits.split(","):
        df = parts[split].reset_index(drop=True)
        print(f"scoring {split} ({len(df)} reviews)...")
        probs, ntok = score(model, tok, df, cfg["max_len"], device, a.batch)
        out.append(pd.DataFrame({"split": split, "domain": df["domain"], "label": df["label"],
                                 "prob": probs, "n_tokens": ntok, "truncated": ntok >= cfg["max_len"]}))
    res = pd.concat(out, ignore_index=True)
    dest = ROOT / "roberta_results" / "roberta_runs" / f"predictions_{cfg['tag']}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(dest, index=False)
    print(f"wrote {dest} ({len(res)} rows)")

    # Print test metrics so they can be compared with the training log
    thr = json.loads((run / "final/thresholds.json").read_text())
    for d, g in res[res.split == "test"].groupby("domain"):
        m = T.metrics_at(g.prob.values, g.label.values, thr[d])
        print(f"  TEST {d} (thr {thr[d]:.2f}): " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
