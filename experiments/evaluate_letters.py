"""Generate paired local review material from a fixed JSONL holdout, then aggregate human scores."""

import argparse
import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel

from resumeanalysis.analysis import AnalysisRequest
from resumeanalysis.config import Settings
from resumeanalysis.cover_letter import CoverLetters
from resumeanalysis.embeddings import Embeddings
from resumeanalysis.gemma import Gemma
from resumeanalysis.pipeline import Pipeline
from resumeanalysis.registry import HIGHER, LOWER, hashes, verify


def generate(args):
    settings = Settings.from_env().model_copy(update={"gemma_sample": False})
    if settings.adapter_revision == "approved":
        raise ValueError("Pin the previous adapter by commit")
    if args.local_adapter and settings.adapter_revision:
        raise ValueError("Load the local candidate on the base")
    gen = Gemma(settings)
    gen._load()
    ident = settings.adapter_revision or "base"
    if args.local_adapter:
        verify(args.local_adapter, settings.gemma_model, settings.gemma_revision)
        gen.model = PeftModel.from_pretrained(gen.model, args.local_adapter).eval()
        ident = hashes(args.local_adapter)
        gen.adapter = ident["adapter_model.safetensors"]
    pipe = Pipeline(Embeddings(settings), CoverLetters(settings, gen), settings)
    raw = args.holdout.read_bytes()
    examples = {}
    for line in raw.splitlines():
        row = json.loads(line)
        req = AnalysisRequest.model_validate(row["request"])
        match = pipe.match(req)
        if not match["relevant"] or row["id"] in examples:
            raise ValueError("Use unique held-out relevant cases")
        if settings.gemma_device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        _, _, _, letter, _ = pipe.draft(req, match)
        if settings.gemma_device == "cuda":
            torch.cuda.synchronize()
        examples[row["id"]] = dict(
            domain=req.vacancy.normalized()["domain"],
            letter=letter,
            latency_s=time.perf_counter() - start,
            length_words=len(letter.split()),
            peak_memory_mb=torch.cuda.max_memory_allocated() / 2**20
            if settings.gemma_device == "cuda"
            else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            **{k: None for k in HIGHER | {"hallucination_rate"}},
        )
    with args.output.open("x") as out:
        json.dump(
            dict(identity=ident, holdout_sha256=hashlib.sha256(raw).hexdigest(), cases=examples),
            out,
            indent=2,
        )


def aggregate(args):
    reports = {
        k: json.loads(getattr(args, k).read_text()) for k in ("base", "previous", "candidate")
    }
    baseline = reports["base"]
    if baseline["identity"] != "base" or reports["previous"]["identity"] not in {
        args.previous_commit,
        "base",
    }:
        raise ValueError("Unexpected policy identity")
    if reports["previous"]["identity"] == "base" and reports["previous"] != baseline:
        raise ValueError("For a first adapter, use the identical base report for both references")
    review = dict(
        candidate_sha256=reports["candidate"]["identity"],
        holdout_sha256=baseline["holdout_sha256"],
        sample_count=len(baseline["cases"]),
        previous_commit=args.previous_commit,
        previous_policy=reports["previous"]["identity"],
    )
    if not review["sample_count"]:
        raise ValueError("Empty holdout")
    domains = {}
    for variant, data in reports.items():
        if (
            data["holdout_sha256"] != review["holdout_sha256"]
            or data["cases"].keys() != baseline["cases"].keys()
        ):
            raise ValueError("Unpaired evaluation")
        by_domain = defaultdict(list)
        for case, row in data["cases"].items():
            if row["domain"] != baseline["cases"][case]["domain"]:
                raise ValueError("Domain mismatch")
            for k in HIGHER | {"hallucination_rate"}:
                if type(row[k]) not in (int, float) or not 0 <= row[k] <= 1:
                    raise ValueError("Complete all human ratings on a 0 to 1 scale")
            by_domain[row["domain"]].append(row)

        def metrics(rows):
            return {k: mean(r[k] for r in rows) for k in HIGHER | LOWER}

        review[variant] = metrics(data["cases"].values())
        domains[variant] = {d: metrics(rows) for d, rows in by_domain.items()}
    review["by_domain"] = domains
    with args.output.open("x") as out:
        json.dump(review, out, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    g = sub.add_parser("generate")
    g.add_argument("holdout", type=Path)
    g.add_argument("output", type=Path)
    g.add_argument("--local-adapter", type=Path)
    a = sub.add_parser("aggregate")
    for name in ("base", "previous", "candidate", "output"):
        a.add_argument(name, type=Path)
    a.add_argument("--previous-commit", required=True)
    args = parser.parse_args()
    (generate if args.action == "generate" else aggregate)(args)


if __name__ == "__main__":
    main()
