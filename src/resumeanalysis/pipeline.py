"""Transport-independent analysis and local database linkage."""

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from .analysis import digest, load_classifier
from .analysis import select as choose
from .models import ApplicationBinding, ApplicationEvent, Generation
from .outcomes import Event, RewardPolicy, outcome
from .prompts import UNTRUSTED_INPUT_RULES, build_messages, format_untrusted_input
from .schemas import CoverLetterRequest


class Summary(BaseModel):
    excerpts: list[str] = Field(min_length=1, max_length=4)


class Pipeline:
    def __init__(self, encoder, letters, settings):
        self.encoder, self.letters, self.settings = encoder, letters, settings
        self.classifier = load_classifier()

    def match(self, req):
        return choose(req, self.classifier, self.encoder)

    def summarize(self, job):
        j = job.normalized()
        summary_fields = (
            "title",
            "organization",
            "description",
            "skills",
            "location",
            "city",
            "salary",
            "salary_min",
            "salary_max",
            "currency",
            "salary_period",
            "gross",
            "employment_type",
            "work_schedule",
            "working_hours",
            "work_format",
            "experience",
            "specialization",
        )
        context = {key: j[key] for key in summary_fields if key in j}
        messages = [
            {
                "role": "system",
                "content": UNTRUSTED_INPUT_RULES
                + ' Return JSON {"excerpts":[...]} with up to four short exact quotations from the job description covering duties and requirements.',
            },
            {"role": "user", "content": format_untrusted_input("vacancy", context)},
        ]
        backend = self.letters.backend
        raw = (
            backend.complete(messages)[0]
            if hasattr(backend, "complete")
            else backend.generate(messages)
        )
        summary = Summary.model_validate_json(raw)
        if any(not x.strip() or x not in j["description"] for x in summary.excerpts):
            raise ValueError("Unverified summary excerpt")
        facts = [
            j.get(k)
            for k in ("title", "organization", "location", "salary", "work_schedule", "work_format")
        ]
        return "\n".join([*(str(x) for x in facts if x), *summary.excerpts, *j["skills"]])

    def draft(self, req, result):
        r = next(r for r in req.resumes if r.resume_id == result["resume_id"])
        j = req.vacancy.normalized()
        letter = CoverLetterRequest(
            resume_text=r.text,
            vacancy_title=j["title"],
            vacancy_description=j["description"],
            instructions=req.instructions,
        )
        messages = build_messages(letter, self.settings.letter_max_words)
        messages[-1]["content"] += "\n" + format_untrusted_input(
            "job_metadata",
            {
                "domain": j["domain"],
                "requirements": j["skills"],
                "confirmed_skills": result["matched_skills"],
            },
        )
        backend = self.letters.backend
        if hasattr(backend, "complete"):
            output, trace = backend.complete(messages, letter=True)
        else:
            output, trace = backend.generate(messages), {"stochastic": False}
        return r, j, messages, self.letters.validate(output, letter), trace

    def analyze(self, req):
        result = self.match(req)
        result.update(summary=self.summarize(req.vacancy), generation_id=None, cover_letter=None)
        if not result["relevant"]:
            return result, None
        r, j, messages, letter, trace = self.draft(req, result)
        result.update(
            cover_letter=letter, generation_id=str(uuid4()), adapter_version=trace.get("adapter")
        )
        q, p = r.evidence()
        payload = dict(
            resume=r.model_dump(mode="json"),
            resume_version=digest(r.text),
            qualification=q.model_dump(),
            parsed_preferences=p.model_dump(mode="json"),
            vacancy=req.vacancy.model_dump(mode="json"),
            normalized=j,
            messages=messages,
            letter=result["cover_letter"],
            trace=trace,
            prompt_version=digest(messages[0]["content"]),
            classifier=result["model_version"],
        )
        return result, Generation(
            generation_id=result["generation_id"],
            user_id=req.user_id,
            created=datetime.now(timezone.utc),
            payload=payload,
        )


async def record(session, event, days, policy=RewardPolicy()):
    gen = await session.scalar(
        select(Generation)
        .where(Generation.generation_id == event.generation_id, Generation.user_id == event.user_id)
        .with_for_update()
    )
    if gen is None:
        raise LookupError("Unknown generation")
    if event.occurred < gen.created or event.occurred > datetime.now(timezone.utc):
        raise ValueError("Invalid event time")
    await session.execute(
        insert(ApplicationBinding)
        .values(
            user_id=event.user_id,
            application_id=event.application_id,
            generation_id=gen.generation_id,
        )
        .on_conflict_do_nothing()
    )
    binding = await session.get(ApplicationBinding, (event.user_id, event.application_id))
    if binding is None or binding.generation_id != gen.generation_id:
        raise ValueError("Conflicting application attribution")
    payload = event.model_dump(mode="json")
    history = [
        Event.model_validate(p)
        for p in await session.scalars(
            select(ApplicationEvent.payload).where(
                ApplicationEvent.generation_id == gen.generation_id
            )
        )
    ]
    if any(
        e.application_id != event.application_id
        or (
            event.status == "sent"
            and e.status == "sent"
            and (e.sent_letter, e.consent_to_training, e.occurred)
            != (event.sent_letter, event.consent_to_training, event.occurred)
        )
        for e in history
    ):
        raise ValueError("Conflicting application attribution")
    receipt = await session.scalar(
        insert(ApplicationEvent)
        .values(event_id=event.event_id, generation_id=gen.generation_id, payload=payload)
        .on_conflict_do_nothing()
        .returning(ApplicationEvent.event_id)
    )
    if receipt:
        history.append(event)
    elif (await session.get(ApplicationEvent, event.event_id)).payload != payload:
        raise ValueError("Conflicting event ID")
    return dict(
        recorded=bool(receipt),
        **outcome(history, gen.payload["letter"], datetime.now(timezone.utc), days, policy),
    )
