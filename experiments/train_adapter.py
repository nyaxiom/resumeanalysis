"""Run one local, on-policy LoRA update. Candidate output always requires offline review."""

import argparse
import asyncio
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from peft import LoraConfig, get_peft_model

from resumeanalysis.config import Settings
from resumeanalysis.gemma import Gemma
from resumeanalysis.models import TrainingRun
from resumeanalysis.policy_training import cohort, policy_step
from resumeanalysis.registry import export_config, hashes, verify
from resumeanalysis.storage import Storage


async def batches(s, domain, as_of):
    store = Storage(s.database_url.get_secret_value())
    try:
        async with store.sessions.begin() as session:
            return await cohort(session, s.observation_days, domain, as_of, s.reward_policy)
    finally:
        await store.close()


async def save_run(settings, run_id, details):
    store = Storage(settings.database_url.get_secret_value())
    try:
        async with store.sessions.begin() as session:
            session.add(TrainingRun(run_id=run_id, payload=details))
    finally:
        await store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain")
    parser.add_argument("--min-count", type=int, default=100)
    parser.add_argument("--min-positive", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--optimizer-state",
        type=Path,
        help="Local trusted optimizer state from the parent checkpoint",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Adapter config; policy scoring always uses eval mode",
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--kl", type=float, default=0.01)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument(
        "--target", default=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
    )
    args = parser.parse_args()
    s = Settings.from_env()
    if s.adapter_revision == "approved":
        raise ValueError("Pin the exact parent adapter SHA for training")
    as_of = datetime.now(timezone.utc)
    rows = asyncio.run(batches(s, args.domain, as_of))
    batch = [
        r
        for r in rows
        if (r["base"], r["revision"], r["adapter"], r["dtype"], r["quantization"])
        == (
            s.gemma_model,
            s.gemma_revision,
            s.adapter_revision,
            s.gemma_dtype,
            s.gemma_quantization,
        )
    ][: args.batch_size]
    if len(batch) < args.min_count or sum(r["reward"] > 0 for r in batch) < args.min_positive:
        raise SystemExit("Insufficient eligible same-policy trajectories")
    if args.output.exists():
        raise ValueError("Choose a new checkpoint directory")
    base = Gemma(s)
    base._load(trainable=True)
    if s.adapter_revision:
        model = base.model
        model.set_adapter("default")
    else:
        model = get_peft_model(
            base.model,
            LoraConfig(
                r=args.rank,
                lora_alpha=args.alpha,
                target_modules=args.target,
                lora_dropout=args.dropout,
                task_type="CAUSAL_LM",
            ),
        )
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(
        "lora_" not in n for n, p in model.named_parameters() if p.requires_grad
    ):
        raise ValueError("Unexpected trainable parameters")
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    if args.optimizer_state:
        opt.load_state_dict(torch.load(args.optimizer_state, map_location="cpu", weights_only=True))
    loss = policy_step(
        model,
        batch,
        opt,
        min_count=args.min_count,
        min_positive=args.min_positive,
        base=s.gemma_model,
        revision=s.gemma_revision,
        adapter=s.adapter_revision,
        clip=args.clip,
        kl_weight=args.kl,
    )
    run_id = str(uuid4())
    details = dict(
        reward_function="interview-v1",
        reward_settings=s.reward_policy.model_dump(),
        loss=loss,
        parent=s.adapter_revision,
        base=s.gemma_model,
        revision=s.gemma_revision,
        as_of=as_of.isoformat(),
        observation_days=s.observation_days,
        domain=args.domain,
        optimizer_lr=opt.param_groups[0]["lr"],
        clip=args.clip,
        kl=args.kl,
        cohort=[
            {k: r[k] for k in ("generation_id", "domain", "reward", "event_ids")} for r in batch
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        checkpoint = Path(tmp) / "checkpoint"
        model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
        export_config(checkpoint)
        torch.save(opt.state_dict(), checkpoint / "optimizer.pt")
        (checkpoint / "manifest.json").write_text(
            json.dumps(
                dict(base=s.gemma_model, revision=s.gemma_revision, sha256=hashes(checkpoint))
            )
        )
        verify(checkpoint, s.gemma_model, s.gemma_revision)
        details.update(run_id=run_id, sha256=hashes(checkpoint))
        (checkpoint / "local-run.json").write_text(json.dumps(details))
        os.rename(checkpoint, args.output)
    asyncio.run(save_run(s, run_id, details))


if __name__ == "__main__":
    main()
