"""Build a new split directory excluding pairs with cross-split near-duplicate entities."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def shingles(text):
    words = re.findall(r"\w+", text.casefold())
    width = min(5, len(words))
    return {tuple(words[i : i + width]) for i in range(len(words) - width + 1)}


def clean(source, dest, threshold=0.8):
    manifest = json.loads((source / "manifest.json").read_text())
    seen = {"candidate": {}, "vacancy": {}}
    removed = {}
    dest.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation", "test"):
        raw = (source / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["splits"][split]["sha256"]:
            raise ValueError("Split hash mismatch")
        current = {"candidate": {}, "vacancy": {}}
        banned = set()
        output = []
        for line in raw.splitlines(keepends=True):
            r = json.loads(line)
            for kind, identity, text in (
                ("candidate", r["candidate_id"], r["profile"]["resume_text"]),
                ("vacancy", r["vacancy_id"], r["vacancy"]["description"]),
            ):
                if identity in current[kind]:
                    continue
                tokens = current[kind][identity] = shingles(text)
                if identity in seen[kind] or any(
                    len(tokens & other) >= threshold * len(tokens | other)
                    for other in seen[kind].values()
                ):
                    banned.add((kind, identity))
            if ("candidate", r["candidate_id"]) not in banned and (
                "vacancy",
                r["vacancy_id"],
            ) not in banned:
                output.append((r, line))
        filtered = b"".join(line for _, line in output)
        (dest / f"{split}.jsonl").write_bytes(filtered)
        kept = [r for r, _ in output]
        for kind in seen:
            seen[kind].update({r[f"{kind}_id"]: current[kind][r[f"{kind}_id"]] for r in kept})
        removed[split] = manifest["splits"][split]["rows"] - len(kept)
        manifest["splits"][split] = {
            "rows": len(kept),
            "positives": sum(r["label"] for r in kept),
            "candidates": len({r["candidate_id"] for r in kept}),
            "vacancies": len({r["vacancy_id"] for r in kept}),
            "sha256": hashlib.sha256(filtered).hexdigest(),
        }
    manifest.update(
        near_duplicate_policy=f"Word 5-shingle Jaccard >= {threshold}, exclude later split pairs",
        removed_pairs=removed,
    )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(removed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    clean(args.source, args.destination)
