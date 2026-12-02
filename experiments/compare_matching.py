"""Compare TF-IDF and a partially fine-tuned multilingual pair encoder on validation only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


def rows(path, split):
    raw = (path / f"{split}.jsonl").read_bytes()
    manifest = json.loads((path / "manifest.json").read_text())
    if hashlib.sha256(raw).hexdigest() != manifest["splits"][split]["sha256"]:
        raise ValueError("Split digest mismatch")
    result = []
    for line in raw.splitlines():
        pair = json.loads(line)
        p, v = pair["profile"], pair["vacancy"]
        result.append(
            (
                p["resume_text"] + "\nSkills: " + ", ".join(p["skills"]),
                v["title"] + "\n" + v["description"],
                pair["label"],
            )
        )
    return result


def compare(args):
    torch.manual_seed(42)
    train, val = (rows(args.data, split) for split in ("train", "validation"))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    vectorizer.fit([text for pair in train for text in pair[:2]])

    def overlap(pairs):
        a, b, _ = zip(*pairs, strict=True)
        return vectorizer.transform(a).multiply(vectorizer.transform(b)).tocsr()

    def evaluate(pairs, probabilities):
        labels = [r[2] for r in pairs]
        score, _, threshold = max(
            (f1_score(labels, probabilities >= t, average="macro"), -abs(t - 0.5), t)
            for t in np.linspace(0.2, 0.8, 61)
        )
        return {"validation_macro_f1": float(score), "threshold": float(threshold)}

    tfidf = LogisticRegression().fit(overlap(train), [r[2] for r in train])
    report = {"tfidf_lr": evaluate(val, tfidf.predict_proba(overlap(val))[:, 1])}
    kwargs = {"revision": REVISION} if args.local is None else {"local_files_only": True}
    model = AutoModelForSequenceClassification.from_pretrained(args.local or MODEL, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(args.local or MODEL, **kwargs)
    model.requires_grad_(False)
    model.base_model.encoder.layer[-1].requires_grad_(True)
    model.classifier.requires_grad_(True)
    model.to(args.device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)

    def forward(batch):
        a, b, y = zip(*batch, strict=True)
        tokens = tokenizer(
            list(a),
            list(b),
            padding=True,
            truncation="longest_first",
            max_length=192,
            return_tensors="pt",
        ).to(args.device)
        return model(**tokens).logits.flatten(), torch.tensor(
            y, dtype=torch.float32, device=args.device
        )

    order = torch.randperm(len(train)).tolist()
    model.train()
    for i in range(0, len(order), 8):
        logits, labels = forward([train[j] for j in order[i : i + 8]])
        optimizer.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(logits, labels).backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        scores = torch.cat(
            [forward(val[i : i + 8])[0].sigmoid().cpu() for i in range(0, len(val), 8)]
        )
    report.update(
        cross_encoder=evaluate(val, scores.numpy()),
        model=MODEL,
        revision=REVISION,
        seed=42,
        epochs=1,
        max_tokens=192,
        trainable_layers="final encoder block and classifier",
        train_rows=len(train),
        validation_rows=len(val),
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--device", default="cpu")
    compare(parser.parse_args())
