import argparse
import dataclasses
import json
import math
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding,
                          EarlyStoppingCallback)


TRUE_STRINGS = {"1", "true", "yes", "spoiler", "y", "t"}
FALSE_STRINGS = {"0", "false", "no", "not_spoiler", "no_spoiler", "n", "f"}


# Convert a spoiler label (bool, number or string) to 0 or 1
def normalize_label(v):
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return int(v)
    s = str(v).strip().lower()
    if s in TRUE_STRINGS:
        return 1
    if s in FALSE_STRINGS:
        return 0
    raise ValueError(f"Unrecognized label value: {v!r}")


# Load a review file into a table with text, label, domain and item_id columns
def load_file(path, domain, text_col, label_col, item_col=None):
    base = path[:-3] if path.endswith(".gz") else path
    if base.endswith((".jsonl", ".json")):
        try:
            df = pd.read_json(path, lines=True, compression="infer")
        except ValueError:
            df = pd.read_json(path, compression="infer")
    else:
        df = pd.read_csv(path, compression="infer")
    missing = [c for c in (text_col, label_col) if c not in df.columns]
    if missing:
        raise KeyError(f"{domain} file {path}: missing column(s) {missing}. "
                       f"Available columns: {list(df.columns)}")
    if isinstance(df[text_col].iloc[0], list):
        df[text_col] = df[text_col].apply(
            lambda s: " ".join(x[1] if isinstance(x, (list, tuple)) else str(x) for x in s))
    cols = {text_col: "text", label_col: "label"}
    if item_col:
        if item_col in df.columns:
            cols[item_col] = "item_id"
        else:
            print(f"WARNING: {domain} file has no column {item_col!r}; splitting without grouping")
    df = df.rename(columns=cols)[list(cols.values())]
    df["label"] = df["label"].map(normalize_label)
    df["domain"] = domain
    if "item_id" in df.columns:
        df["item_id"] = domain + "_" + df["item_id"].astype(str)
    return df.dropna(subset=["text"])


# Split 70/15/15 into train/val/test, keeping each movie or book in only one split
def split(df, seed):
    if "item_id" in df.columns:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        tr, rest = next(gss.split(df, groups=df["item_id"]))
        train, rest = df.iloc[tr], df.iloc[rest]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        va, te = next(gss.split(rest, groups=rest["item_id"]))
        return train, rest.iloc[va], rest.iloc[te]
    train, rest = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    return train, val, test


# Return a tokenizer that tags each review with its domain and keeps its start and end when too long
def make_tokenize_fn(tok, max_len, head_frac=0.5):
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    budget = max_len - 2
    head = int(budget * head_frac)

    def fn(batch):
        texts = [f"[{d.upper()}] {t}" for d, t in zip(batch["domain"], batch["text"])]
        ids = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
        out = []
        for x in ids:
            if len(x) > budget:
                x = x[:head] + x[-(budget - head):]
            out.append([cls_id] + list(x) + [sep_id])
        return {"input_ids": out, "attention_mask": [[1] * len(x) for x in out]}
    return fn


# Trainer that weights the loss toward the rarer spoiler class and keeps eval in order
class WeightedTrainer(Trainer):
    def __init__(self, class_weights, **kw):
        super().__init__(**kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss

    def _get_eval_sampler(self, eval_dataset):
        if eval_dataset is None:
            return None
        return torch.utils.data.SequentialSampler(eval_dataset)


# Convert model outputs to spoiler probabilities
def probs_from_logits(logits):
    return torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()


THRESHOLDS = np.linspace(0.05, 0.95, 91)


# Find the decision threshold with the best F1
def tune_threshold(probs, labels):
    labels = np.asarray(labels).astype(bool)
    preds = probs[None, :] >= THRESHOLDS[:, None]
    tp = (preds & labels).sum(1)
    fp = (preds & ~labels).sum(1)
    fn = (~preds & labels).sum(1)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(THRESHOLDS)), where=(2 * tp + fp + fn) > 0)
    i = int(np.argmax(f1))
    return float(THRESHOLDS[i]), float(f1[i])


# Compute an AUC metric, or NaN if only one class is present
def _safe(fn, labels, scores):
    return fn(labels, scores) if len(np.unique(labels)) == 2 else float("nan")


# Compute F1, precision, recall, ROC-AUC, PR-AUC and spoiler rate at a threshold
def metrics_at(probs, labels, thr):
    preds = (probs >= thr).astype(int)
    return {"f1": f1_score(labels, preds, zero_division=0),
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0),
            "roc_auc": _safe(roc_auc_score, labels, probs),
            "pr_auc": _safe(average_precision_score, labels, probs),
            "base_rate": float(np.mean(labels))}


# Average each metric across domains
def macro(per_domain, keys=("f1", "precision", "recall", "roc_auc", "pr_auc")):
    return {k: float(np.nanmean([m[k] for m in per_domain.values()])) for k in keys}


# Round metrics for printing
def fmt(m):
    return {k: round(v, 4) for k, v in m.items()}


# Return the validation metric function, which scores each domain separately plus macro averages
def make_compute_metrics(domains):
    domains = np.asarray(domains)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs, labels = probs_from_logits(logits), np.asarray(labels)
        if len(labels) != len(domains):
            raise ValueError(f"compute_metrics got {len(labels)} predictions for {len(domains)} domain tags")
        out, per = {}, {}
        for d in np.unique(domains):
            m = domains == d
            thr, best_f1 = tune_threshold(probs[m], labels[m])
            per[d] = {"pr_auc": _safe(average_precision_score, labels[m], probs[m]),
                      "roc_auc": _safe(roc_auc_score, labels[m], probs[m]), "best_f1": best_f1}
            out.update({f"{k}_{d}": v for k, v in per[d].items()})
            out[f"best_thr_{d}"] = thr
        out.update({f"{k}_macro": v for k, v in macro(per, ("pr_auc", "roc_auc", "best_f1")).items()})
        out["pr_auc_pooled"] = _safe(average_precision_score, labels, probs)
        return out
    return compute_metrics


# Print a split's size and spoiler rate per domain
def describe_split(name, df):
    parts = [f"{d}: n={len(g)} spoiler rate={g.label.mean():.3f}" for d, g in df.groupby("domain")]
    print(f"{name:5s} n={len(df)} spoiler rate={df.label.mean():.3f} | " + " | ".join(parts))


# Train RoBERTa on book and movie reviews, then report test results per domain
def main():
    # Read command-line options
    p = argparse.ArgumentParser()
    p.add_argument("--movie-file"); p.add_argument("--book-file")
    p.add_argument("--text-col", default="text"); p.add_argument("--label-col", default="label")
    p.add_argument("--item-col", default=None)
    for d in ("movie", "book"):
        p.add_argument(f"--{d}-text-col"); p.add_argument(f"--{d}-label-col")
        p.add_argument(f"--{d}-item-col")
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/roberta-spoiler")
    p.add_argument("--max-per-domain", type=int, default=None,
                   help="randomly subsample at most N reviews per domain")
    p.add_argument("--eval-steps", type=int, default=500,
                   help="evaluate + checkpoint every N steps")
    a = p.parse_args()

    # Load both datasets, subsample, shuffle and split into train/val/test
    frames = []
    for d in ("movie", "book"):
        path = getattr(a, f"{d}_file")
        if not path:
            continue
        frames.append(load_file(
            path, d,
            text_col=getattr(a, f"{d}_text_col") or a.text_col,
            label_col=getattr(a, f"{d}_label_col") or a.label_col,
            item_col=getattr(a, f"{d}_item_col") or a.item_col,
        ))
    if a.max_per_domain:
        frames = [f.sample(n=min(len(f), a.max_per_domain), random_state=a.seed) for f in frames]
    df = pd.concat(frames, ignore_index=True)
    if "item_id" in df.columns:
        no_id = df["item_id"].isna()
        df.loc[no_id, "item_id"] = "review_" + df.index[no_id].astype(str)
    df = df.sample(frac=1, random_state=a.seed)
    train_df, val_df, test_df = split(df, a.seed)
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        describe_split(name, part)

    # Tokenize every split
    tok = AutoTokenizer.from_pretrained(a.model)
    keep = ["text", "label", "domain"]
    ds = DatasetDict({k: Dataset.from_pandas(v[keep].reset_index(drop=True))
                      for k, v in [("train", train_df), ("val", val_df), ("test", test_df)]})
    ds = ds.map(make_tokenize_fn(tok, a.max_len), batched=True, remove_columns=["text"])
    ds = ds.rename_column("label", "labels")

    # Weight the loss by how rare each class is in training
    counts = np.bincount(train_df.label, minlength=2)
    class_weights = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float)

    # Set up training options, keeping only the ones this transformers version supports
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2)
    total_steps = math.ceil(len(ds["train"]) / a.batch) * a.epochs
    wanted = dict(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch * 2,
        warmup_steps=max(1, int(0.06 * total_steps)), weight_decay=0.01, lr_scheduler_type="linear",
        eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps,
        load_best_model_at_end=True, metric_for_best_model="pr_auc_macro", greater_is_better=True,
        save_total_limit=2, logging_steps=min(50, max(1, a.eval_steps // 2)), seed=a.seed,
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        group_by_length=True, report_to="none",
    )
    supported = {f.name for f in dataclasses.fields(TrainingArguments)}
    if "eval_strategy" not in supported and "evaluation_strategy" in supported:
        wanted["evaluation_strategy"] = wanted.pop("eval_strategy")
    if "group_by_length" not in supported and "train_sampling_strategy" in supported:
        wanted["train_sampling_strategy"] = "group_by_length"
        del wanted["group_by_length"]
    dropped = sorted(k for k in wanted if k not in supported)
    if dropped:
        print(f"note: this transformers version doesn't support {dropped}; skipping them")
    kwargs = {k: v for k, v in wanted.items() if k in supported}
    try:
        args = TrainingArguments(**kwargs)
    except ValueError as e:
        if "train_sampling_strategy" not in kwargs:
            raise
        print(f"note: train_sampling_strategy='group_by_length' rejected ({e}); using the default")
        del kwargs["train_sampling_strategy"]
        args = TrainingArguments(**kwargs)
    print(f"length-grouped batching: {kwargs.get('group_by_length') or kwargs.get('train_sampling_strategy') == 'group_by_length'}")

    # Train with early stopping on validation macro PR-AUC
    trainer = WeightedTrainer(
        class_weights=class_weights, model=model, args=args,
        train_dataset=ds["train"].remove_columns(["domain"]),
        eval_dataset=ds["val"].remove_columns(["domain"]),
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=make_compute_metrics(ds["val"]["domain"]),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()
    trainer.compute_metrics = None

    # Get spoiler probabilities, labels and domains for a split, checked to be in order
    def predict(split_name):
        out = trainer.predict(ds[split_name].remove_columns(["domain"]))
        labels = np.array(ds[split_name]["labels"])
        if not np.array_equal(np.asarray(out.label_ids), labels):
            raise RuntimeError(f"{split_name} predictions are not in dataset order; "
                               "per-domain metrics would be computed on the wrong rows")
        return probs_from_logits(out.predictions), labels, np.array(ds[split_name]["domain"])

    # Pick the best threshold for each domain on validation
    val_probs, val_labels, val_domains = predict("val")
    thresholds = {}
    for d in np.unique(val_domains):
        m = val_domains == d
        thresholds[d], f1 = tune_threshold(val_probs[m], val_labels[m])
        print(f"best val threshold [{d}]: {thresholds[d]:.2f} (val F1 {f1:.4f})")

    # Report test results per domain, macro-averaged and pooled
    test_probs, test_labels, domains = predict("test")
    per = {}
    for d in np.unique(domains):
        m = domains == d
        thr = thresholds.get(d, 0.5)
        per[d] = metrics_at(test_probs[m], test_labels[m], thr)
        print(f"TEST {d} (thr {thr:.2f}):", fmt(per[d]))
    print("TEST macro (headline):", fmt(macro(per)))
    row_thr = np.array([thresholds.get(d, 0.5) for d in domains])
    print("TEST pooled (per-domain thresholds; AUCs inflated by base-rate gap):",
          fmt(metrics_at(test_probs, test_labels, row_thr)))

    # Save the model, tokenizer and thresholds
    trainer.save_model(f"{a.out}/final"); tok.save_pretrained(f"{a.out}/final")
    with open(f"{a.out}/final/thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)


if __name__ == "__main__":
    main()
