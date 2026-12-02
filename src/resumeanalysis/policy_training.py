"""Single on-policy update per immutable cohort, independent of serving processes."""

from datetime import datetime, timezone

import torch
from sqlalchemy import select

from .models import ApplicationEvent, Generation
from .outcomes import Event, RewardPolicy, outcome


async def cohort(session, days, domain=None, as_of=None, policy=RewardPolicy()):
    """Local-only export. Token IDs are sensitive and can reconstruct original text."""
    as_of = as_of or datetime.now(timezone.utc)
    result = []
    for gen in await session.scalars(select(Generation).order_by(Generation.generation_id)):
        p = gen.payload
        if domain and p["normalized"]["domain"] != domain:
            continue
        events = [
            Event.model_validate(x)
            for x in await session.scalars(
                select(ApplicationEvent.payload).where(
                    ApplicationEvent.generation_id == gen.generation_id
                )
            )
        ]
        label = outcome(events, p["letter"], as_of, days, policy)
        if label["eligible"] and p["trace"]["stochastic"]:
            result.append(
                dict(
                    **p["trace"],
                    reward=label["reward"],
                    generation_id=gen.generation_id,
                    domain=p["normalized"]["domain"],
                    event_ids=sorted(e.event_id for e in events if e.occurred <= as_of),
                )
            )
    return result


def policy_step(
    model,
    batch,
    optimizer,
    *,
    min_count,
    min_positive,
    base,
    revision,
    adapter,
    clip=1.0,
    baseline=0.5,
    tolerance=0.01,
    kl_weight=0.0,
):
    """Full-softmax ancestral sampling, no truncation. Reject replay under a different policy."""
    if len(batch) < max(1, min_count) or sum(b["reward"] > 0 for b in batch) < min_positive:
        raise ValueError("Insufficient completed outcomes")
    if len({b["generation_id"] for b in batch}) != len(batch):
        raise ValueError("Repeated trajectory")
    model.eval()
    optimizer.zero_grad()
    losses = []
    for b in batch:
        if not b["stochastic"] or (b["base"], b["revision"], b["adapter"]) != (
            base,
            revision,
            adapter,
        ):
            raise ValueError("Off-policy trajectory")
        n = len(b["context_ids"])
        ids = torch.tensor([b["context_ids"] + b["action_ids"]], device=model.device)
        logits = model(input_ids=ids).logits[0, n - 1 : -1].float()
        temperature = b.get("temperature", 1.0)
        logp = (logits / temperature).log_softmax(-1)
        acted = logp.gather(1, ids[0, n:, None]).flatten()
        old = torch.tensor(b["behavior_logp"], device=model.device)
        if old.shape != acted.shape or not torch.allclose(
            old, acted.detach(), atol=tolerance, rtol=0
        ):
            raise ValueError("Behavior probability mismatch")
        loss = -(b["reward"] - baseline) * acted.sum()
        if kl_weight:
            with torch.no_grad(), model.disable_adapter():
                ref = (
                    model(input_ids=ids).logits[0, n - 1 : -1].float() / temperature
                ).log_softmax(-1)
            loss += kl_weight * (logp.exp() * (logp - ref)).sum(-1).mean()
        (loss / len(batch)).backward()
        losses.append(float(loss.detach()))
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return sum(losses) / len(losses)
