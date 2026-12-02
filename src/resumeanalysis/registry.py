"""Private adapter-only registry. Production pin changes take effect on worker restart."""

import hashlib
import json
import math
import os
import re
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

FILES = ("adapter_model.safetensors", "adapter_config.json")


def hashes(directory):
    result = {}
    for name in FILES:
        with (directory / name).open("rb") as f:
            result[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def export_config(directory):
    """Persist only the settings consumed by this worker's text-attention LoRA."""
    path = directory / "adapter_config.json"
    config = json.loads(path.read_text())
    keys = (
        "base_model_name_or_path",
        "peft_type",
        "task_type",
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "inference_mode",
        "bias",
    )
    path.write_text(json.dumps({k: config[k] for k in keys}, indent=2) + "\n")


def verify(directory, base, revision):
    from safetensors import safe_open

    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest != {"base": base, "revision": revision, "sha256": hashes(directory)}:
        raise ValueError("Incompatible or damaged adapter")
    cfg = json.loads((directory / "adapter_config.json").read_text())
    if cfg.get("peft_type") != "LORA" or cfg.get("base_model_name_or_path") != base:
        raise ValueError("Unexpected PEFT configuration")
    allowed = {
        "base_model_name_or_path",
        "peft_type",
        "task_type",
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "inference_mode",
        "bias",
    }
    if set(cfg) != allowed or cfg["task_type"] != "CAUSAL_LM" or cfg["bias"] != "none":
        raise ValueError("Unexpected adapter metadata")
    if not isinstance(cfg["r"], int) or cfg["r"] <= 0 or not isinstance(cfg["target_modules"], str):
        raise ValueError("Invalid adapter rank or targets")
    with safe_open(
        directory / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as weights:
        if not weights.keys():
            raise ValueError("Empty adapter")
        for name in weights.keys():
            if not re.fullmatch(
                r"(?:[a-zA-Z0-9_]+\.)+layers\.\d+\.self_attn\.(?:q_proj|v_proj|k_proj|o_proj)\.lora_[AB]\.weight",
                name,
            ):
                raise ValueError("Unexpected tensor in attention-only adapter")
            shape = weights.get_slice(name).get_shape()
            if len(shape) != 2 or shape[0 if ".lora_A." in name else 1] != cfg["r"]:
                raise ValueError("Unexpected adapter dimensions")


def latest(repo, approved=True):
    info = HfApi(token=os.environ["HF_ADAPTER_READ_TOKEN"]).model_info(
        repo, revision="main" if approved else "training"
    )
    if not info.private:
        raise ValueError("Private registry required")
    return info.sha


def download(repo, commit, base, revision):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Pin the adapter commit")
    for local in (True, False):
        try:
            directory = Path(
                snapshot_download(
                    repo,
                    revision=commit,
                    local_files_only=local,
                    force_download=not local,
                    allow_patterns=[*FILES, "manifest.json"],
                    token=os.environ.get("HF_ADAPTER_READ_TOKEN", False),
                )
            )
            verify(directory, base, revision)
            return directory
        except (OSError, ValueError):
            if not local:
                raise


# Higher values are preferable for these five metrics, lower for the remaining rates/costs.
HIGHER = {"factuality", "resume_alignment", "job_relevance", "grammar", "constraint_compliance"}
LOWER = {"hallucination_rate", "length_words", "latency_s", "peak_memory_mb"}


def validate_review(directory, review, limits):
    if review["candidate_sha256"] != hashes(directory) or not re.fullmatch(
        "[0-9a-f]{64}", review["holdout_sha256"]
    ):
        raise ValueError("Review refers to a different candidate or holdout")
    if not re.fullmatch("[0-9a-f]{40}", review["previous_commit"]):
        raise ValueError("Expected a pinned comparison policy")
    if review["previous_policy"] not in {"base", review["previous_commit"]}:
        raise ValueError("Unidentified previous policy")
    if not isinstance(review["sample_count"], int) or review["sample_count"] < max(
        1, limits["min_count"]
    ):
        raise ValueError("Insufficient evaluation examples")
    if set(limits["metrics"]) != HIGHER | LOWER:
        raise ValueError("Missing required validation gates")
    safe = {}
    for variant in ("base", "previous", "candidate"):
        safe[variant] = {k: float(review[variant][k]) for k in HIGHER | LOWER}
        if not all(math.isfinite(x) for x in safe[variant].values()):
            raise ValueError("Invalid evaluation")
    for key, bounds in limits["metrics"].items():
        value = safe["candidate"][key]
        if not all(math.isfinite(bounds[k]) for k in ("min", "max", "max_regression")):
            raise ValueError("Non-finite acceptance limits")
        if not bounds["min"] <= value <= bounds["max"] or bounds["max_regression"] < 0:
            raise ValueError("Validation gate failed: " + key)
        for reference in ("base", "previous"):
            delta = safe[reference][key] - value if key in HIGHER else value - safe[reference][key]
            if delta > bounds["max_regression"]:
                raise ValueError("Validation regression: " + key)
    return dict(
        metrics=safe,
        holdout_sha256=review["holdout_sha256"],
        sample_count=review["sample_count"],
        previous_commit=review["previous_commit"],
        previous_policy=review["previous_policy"],
        candidate_sha256=review["candidate_sha256"],
    )


def publish(directory, repo, base, revision, review, limits, *, production=False):
    """An authorized reviewer supplies paired ratings on the same independent cases."""
    verify(directory, base, revision)
    safe_review = validate_review(directory, review, limits)
    api = HfApi(token=os.environ["HF_ADAPTER_WRITE_TOKEN"])
    branch = "main" if production else "training"
    prod = api.model_info(repo, revision="main")
    head = prod if production else api.model_info(repo, revision=branch)
    if not prod.private or not head.private or prod.sha != review["previous_commit"]:
        raise ValueError("Expected a private registry at the reviewed production commit")
    if prod.siblings is None:
        raise ValueError("Cannot verify the production file listing")
    file_names = {file.rfilename for file in prod.siblings}
    expected_policy = prod.sha if "adapter_model.safetensors" in file_names else "base"
    if expected_policy != review["previous_policy"]:
        raise ValueError("Review omitted the current production policy")
    return api.create_commit(
        repo_id=repo,
        revision=branch,
        parent_commit=head.sha,
        operations=[
            *(
                CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(directory / n))
                for n in (*FILES, "manifest.json")
            ),
            CommitOperationAdd(
                path_in_repo="validation.json", path_or_fileobj=json.dumps(safe_review).encode()
            ),
        ],
        commit_message="Publish validated LoRA adapter",
    ).oid
