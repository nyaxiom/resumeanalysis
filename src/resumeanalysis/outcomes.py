"""One delayed interview reward per confirmed, unedited generation."""

from datetime import timedelta
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, model_validator

from .schemas import Identifier

REPLY_KIND = {
    "reject": "rejected",
    "test_task": "test_task",
    "interview": "interview",
    "offer": "offer",
    "unknown": "unknown",
}


class RewardPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    ai_weight: float = Field(0, ge=0)
    human_weight: float = Field(0, ge=0)

    def value(self, interview, replies):
        if interview is None:
            return None
        value, total = interview, 1.0
        for attr, weight in (
            ("ai_filter_passed", self.ai_weight),
            ("human_filter_passed", self.human_weight),
        ):
            evidence = next(
                (getattr(e, attr) for e in reversed(replies) if getattr(e, attr) is not None), None
            )
            if evidence is not None:
                value += weight * int(evidence)
                total += weight
        return value / total


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: Identifier
    user_id: Identifier
    application_id: Identifier
    generation_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    status: Literal[
        "generated",
        "sent",
        "pending",
        "acknowledged",
        "viewed",
        "question",
        "reject",
        "rejected",
        "test_task",
        "interview",
        "offer",
        "timeout",
        "unknown",
    ]
    occurred: AwareDatetime
    sent_letter: str | None = Field(None, min_length=1, max_length=20000)
    consent_to_training: StrictBool = False
    ai_filter_passed: StrictBool | None = None
    human_filter_passed: StrictBool | None = None

    @model_validator(mode="after")
    def confirm(self):
        if (self.status == "sent") != (self.sent_letter is not None):
            raise ValueError("The sent event must supply the exact submitted letter")
        return self


def outcome(events, letter, as_of, days, policy=RewardPolicy()):
    events = sorted(
        (e for e in events if e.occurred <= as_of), key=lambda e: (e.occurred, e.event_id)
    )
    sent = next((e for e in events if e.status == "sent"), None)
    if not sent:
        return dict(status="generated", reward=None, within_window=None, eligible=False)
    cutoff = sent.occurred + timedelta(days=days)
    replies = [
        e
        for e in events
        if e.occurred >= sent.occurred
        and e.status not in {"sent", "pending", "generated", "timeout"}
    ]
    success = [e for e in replies if e.status in {"interview", "offer"}]
    rejected = any(e.status in {"reject", "rejected"} for e in replies)
    reward = 1.0 if success else 0.0 if rejected else None
    reward = policy.value(reward, replies)
    latest = replies[-1].status if replies else "timeout" if as_of >= cutoff else "pending"
    return dict(
        status=REPLY_KIND.get(latest, latest),
        reward=reward,
        within_window=True
        if any(e.occurred <= cutoff for e in success)
        else False
        if as_of >= cutoff
        else None,
        eligible=reward is not None and sent.sent_letter == letter and sent.consent_to_training,
    )
