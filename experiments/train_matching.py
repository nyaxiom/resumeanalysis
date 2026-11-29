"""Fit on train, select baseline/threshold on validation, report held-out metrics."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    ndcg_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from resumeanalysis.analysis import features
from resumeanalysis.config import Settings
from resumeanalysis.embeddings import Embeddings


def train(data, output, report):
    encoder = Embeddings(Settings.from_env())
    manifest = json.loads((data / "manifest.json").read_text())
    partitions = {}
    candidate_ids = {}
    for split in ("train", "validation", "test"):
        raw = (data / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["splits"][split]["sha256"]:
            raise ValueError("Split integrity mismatch")
        rows = [json.loads(line) for line in raw.splitlines()]
        candidate_ids[split] = np.array([r["candidate_id"] for r in rows])
        samples = []
        for row in rows:
            p, v = row["profile"], row["vacancy"]
            text = p["resume_text"] + "\nSkills: " + ", ".join(p["skills"])
            job = v["title"] + "\n" + v["description"]
            samples.append(
                (
                    text,
                    job,
                    features(text, p["skills"], v["title"], v["required_skills"])[0],
                    row["label"],
                )
            )
        unique = list(dict.fromkeys(t for a, b, _, _ in samples for t in (a, b)))
        vec = {}
        for i in range(0, len(unique), 32):
            batch = unique[i : i + 32]
            vec.update(zip(batch, encoder.encode_many(batch), strict=True))
        partitions[split] = (
            np.array([x + [np.dot(vec[a], vec[b])] for a, b, x, _ in samples]),
            np.array([y for *_, y in samples]),
        )
    x, y = partitions["train"]
    candidates = []
    for name, cols in [("text-skills", [0, 1, 2]), ("E5", [3]), ("combined", [0, 1, 2, 3])]:
        clf = LogisticRegression().fit(x[:, cols], y)
        X, Y = partitions["validation"]
        pred = clf.predict_proba(X[:, cols])[:, 1]
        best = max(
            (f1_score(Y, pred >= t, average="macro"), -abs(t - 0.5), t)
            for t in np.linspace(0.2, 0.8, 61)
        )
        candidates.append((float(best[0]), name, cols, clf, float(best[2])))
    _, name, cols, clf, t = max(candidates, key=lambda c: c[0])
    weights = np.zeros(4)
    weights[cols] = clf.coef_[0]
    model = dict(
        version="synthetic-pair-lr-v1",
        weights=weights.tolist(),
        intercept=float(clf.intercept_[0]),
        threshold=t,
    )
    _, _, indices, semantic, threshold = next(c for c in candidates if c[1] == "E5")
    model["unstructured"] = {
        "weights": [0, 0, 0, float(semantic.coef_[0, 0])],
        "intercept": float(semantic.intercept_[0]),
        "threshold": threshold,
    }
    output.write_text(json.dumps(model, indent=2) + "\n")
    X, Y = partitions["test"]
    start = time.perf_counter()
    p = clf.predict_proba(X[:, cols])[:, 1]
    d = p >= t
    latency = time.perf_counter() - start
    ranking = []
    for rid in np.unique(candidate_ids["test"]):
        idx = candidate_ids["test"] == rid
        if sum(idx) >= 2 and len(set(Y[idx])) == 2:
            ranking.append((Y[idx][np.argmax(p[idx])], ndcg_score([Y[idx]], [p[idx]], k=3)))
    report.write_text(
        json.dumps(
            dict(
                selected=name,
                val_macro_f1={c[1]: c[0] for c in candidates},
                test_size=len(Y),
                accuracy=accuracy_score(Y, d),
                precision=precision_score(Y, d),
                recall=recall_score(Y, d),
                f1=f1_score(Y, d),
                macro_f1=f1_score(Y, d, average="macro"),
                roc_auc=roc_auc_score(Y, p),
                pr_auc=average_precision_score(Y, p),
                confusion=confusion_matrix(Y, d).tolist(),
                classifier_batch_seconds=latency,
                mixed_label_multi_vacancy_candidates=len(ranking),
                precision_at_1=float(np.mean([e[0] for e in ranking])) if ranking else None,
                ndcg_at_3=float(np.mean([e[1] for e in ranking])) if ranking else None,
                removed_near_duplicate_pairs=manifest.get("removed_pairs"),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                source=manifest["source"],
                splits=manifest["splits"],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    train(args.data, args.model, args.report)
