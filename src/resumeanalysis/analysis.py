"""ApplyPilot DTO normalization, explicit resume evidence and automatic pair matching."""

import hashlib
import json
import re
from functools import lru_cache
from html.parser import HTMLParser
from importlib.resources import files
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import Description, Identifier, Title

Condition = Literal["salary", "location", "work_format", "work_schedule", "employment_type"]


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid")
    salary_min: float | None = Field(None, ge=0, allow_inf_nan=False)
    currency: str | None = None
    salary_period: str | None = None
    gross: bool | None = None
    location: list[str] = Field(default_factory=list)
    work_format: list[str] = Field(default_factory=list)
    work_schedule: list[str] = Field(default_factory=list)
    employment_type: list[str] = Field(default_factory=list)
    relocation: bool | None = None
    additional: list[str] = Field(default_factory=list)
    mandatory: set[Condition] = Field(default_factory=set)


class Qualification(BaseModel):
    role: str | None = None
    specialization: str | None = None
    seniority: str | None = None
    hard_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    resume_id: int
    text: Description
    preferences: Preferences = Field(default_factory=Preferences)
    qualification: Qualification = Field(default_factory=Qualification)

    def evidence(self):
        parsed, pref = parse(self.text)
        return (
            parsed.model_copy(update=self.qualification.model_dump(exclude_unset=True)),
            pref.model_copy(update=self.preferences.model_dump(exclude_unset=True)),
        )


def salary_fields(value: str) -> dict:
    """Recognize common explicit HH ranges without inferring a pay period or tax basis."""
    value = value.casefold().replace("ё", "е").replace("\u00a0", " ").replace("\u202f", " ")
    result = {}
    for currency, pattern in (("RUB", r"руб|₽|\brub\b"), ("USD", r"usd|\$"), ("EUR", r"eur|€")):
        if re.search(pattern, value):
            result["currency"] = currency
    for period, pattern in (
        ("month", r"месяц|/mo\b|month"),
        ("hour", r"в час|/h\b|hour"),
        ("year", r"в год|year|annual"),
    ):
        if re.search(pattern, value):
            result["salary_period"] = period
    if re.search(r"на руки|после (?:вычета )?налог|\bnet\b", value):
        result["gross"] = False
    elif re.search(r"до (?:вычета )?налог|\bgross\b", value):
        result["gross"] = True
    amounts = re.findall(
        r"(?<![\d.,])\d{1,3}(?:[ ,]\d{3})+(?![\d.,])|(?<![\d.,])\d+(?![\d.,])", value
    )
    if not amounts or len(amounts) > 2 or re.search(r"\d\s*(?:тыс|[kmк]\b|%)", value):
        return result
    values = [int(x.replace(" ", "").replace(",", "")) for x in amounts]
    if len(values) == 2 and values[0] <= values[1]:
        result.update(salary_min=values[0], salary_max=values[1])
    elif len(values) == 1:
        if re.search(r"(?:до|up to)\s*[€$]?\s*\d", value):
            result["salary_max"] = values[0]
        elif re.search(r"(?:от|from)\s*[€$]?\s*\d", value):
            result["salary_min"] = values[0]
        else:
            result.update(salary_min=values[0], salary_max=values[0])
    return result


@lru_cache(maxsize=256)
def parse(text: str):
    """Extract explicitly labelled lines only. Cached objects are read-only to callers."""
    aliases = {
        "role": ("title", "role", "должность"),
        "hard_skills": ("skills", "hard skills", "навыки"),
        "soft_skills": ("soft skills",),
        "experience": ("experience", "опыт"),
        "education": ("education", "образование"),
        "languages": ("languages", "языки"),
        "projects": ("projects", "проекты"),
        "specialization": ("specialization", "специализация"),
        "seniority": ("seniority", "уровень"),
        "location": ("location", "город", "города"),
        "work_format": ("work format", "формат работы"),
        "employment_type": ("employment type", "занятость"),
        "work_schedule": ("schedule", "график"),
        "additional": ("preferences", "пожелания"),
    }
    fields = {}
    for line in text.splitlines():
        label, sep, value = line.partition(":")
        if not sep or not value.strip():
            continue
        label = label.strip().casefold()
        if label in ("salary", "salary expectations", "зарплата", "желаемая зарплата"):
            fields.update(salary_fields(value))
        if label in ("relocation", "переезд") and value.strip().casefold() in {
            "yes",
            "no",
            "да",
            "нет",
        }:
            fields["relocation"] = value.strip().casefold() in {"yes", "да"}
        for key, names in aliases.items():
            if label.strip().casefold() in names:
                if key in {"role", "specialization", "seniority"}:
                    fields[key] = value.strip()
                else:
                    fields.setdefault(key, []).extend(
                        x.strip() for x in re.split("[;,]", value) if x.strip()
                    )
    return (
        Qualification(**{k: v for k, v in fields.items() if k in Qualification.model_fields}),
        Preferences(**{k: v for k, v in fields.items() if k in Preferences.model_fields}),
    )


class _PlainText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text = []
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = True
        elif tag in {"p", "div", "li", "br"}:
            self.text.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = False
        elif tag in {"p", "div", "li"}:
            self.text.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.text.append(data)


def plain_text(html):
    parser = _PlainText()
    parser.feed(html)
    parser.close()
    return "\n".join(x.strip() for x in "".join(parser.text).splitlines() if x.strip())


class Job(BaseModel):
    model_config = ConfigDict(extra="allow")
    vacancy_id: Identifier
    domain: Identifier
    title: Title
    description_html: str | None = Field(None, max_length=200000)
    description_plain: Description | None = None
    description: Description | None = None
    enrichment: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def full_text(self):
        if not (self.description_plain or self.description) and self.description_html:
            extracted = plain_text(self.description_html)
            if extracted and len(extracted) <= 20000 and "\x00" not in extracted:
                return self
        if not (self.description_plain or self.description):
            raise ValueError("Supply description_plain or description from the fetched vacancy")
        return self

    def normalized(self):
        fields = {
            **self.enrichment,
            **{k: v for k, v in self.model_dump(exclude={"enrichment"}).items() if v is not None},
        }
        domain = self.domain.casefold().rstrip(".")
        fields["domain"] = "hh.ru" if domain.endswith(".hh.ru") else domain
        if isinstance(fields.get("salary"), str):
            for key, value in salary_fields(fields["salary"]).items():
                fields.setdefault(key, value)
        fields["description"] = self.description_plain or self.description
        if not fields["description"]:
            fields["description"] = plain_text(self.description_html)
        skills = fields.get("skills", [])
        fields["skills"] = (
            [
                x.strip()
                for x in (skills.split(",") if isinstance(skills, str) else skills or [])
                if isinstance(x, str) and x.strip()
            ]
            if isinstance(skills, (list, str))
            else []
        )
        return fields


class CandidateEvaluation(BaseModel):
    resume_id: int | None
    relevant: bool
    qualification_match: float = Field(ge=0, le=1)
    conditions: dict[Condition, Literal["match", "mismatch", "unknown"]]
    matched_skills: list[str]
    unconfirmed_requirements: list[str]
    rejection_reasons: list[str]


class MatchResult(CandidateEvaluation):
    relevance: float = Field(ge=0, le=1)
    model_version: str
    evaluations: list[CandidateEvaluation]


class VacancyAnalysis(MatchResult):
    summary: str | None
    cover_letter: str | None
    generation_id: str | None
    adapter_version: str | None = None


class AnalysisRequest(BaseModel):
    user_id: Identifier
    vacancy: Job
    resumes: list[Resume] = Field(min_length=1, max_length=20)
    instructions: str | None = Field(None, max_length=2000)

    @model_validator(mode="after")
    def unique(self):
        if len({r.resume_id for r in self.resumes}) != len(self.resumes):
            raise ValueError("Duplicate resume ID")
        return self


def canonical(value):
    value = str(value).casefold().strip()
    value = re.sub(r"^(?:формат работы|график работы|тип занятости|work format)\s*:\s*", "", value)
    return {
        "на месте работодателя": "onsite",
        "офисный": "onsite",
        "on-site": "onsite",
        "удаленная работа": "remote",
        "удалённая работа": "remote",
        "гибридный": "hybrid",
        "полная занятость": "full-time",
        "частичная занятость": "part-time",
        "удалённо": "remote",
        "remote work": "remote",
        "office": "onsite",
        "on site": "onsite",
        "full time": "full-time",
        "part time": "part-time",
        "удаленно": "remote",
        "удаленный": "remote",
        "гибрид": "hybrid",
        "офис": "onsite",
    }.get(value, value)


def conditions(p, job):
    result = {}
    for key in ("work_format", "employment_type", "work_schedule", "location"):
        want = getattr(p, key)
        value = job.get("city") or job.get("location") if key == "location" else job.get(key)
        choices = value if isinstance(value, list) else [value]
        observed = {
            canonical(item)
            for x in choices
            if isinstance(x, str)
            for item in re.split(r"\s+(?:или|or)\s+|[;,]", x)
            if item.strip()
        }
        desired = set(map(canonical, want))
        options = {
            "work_format": {"onsite", "remote", "hybrid"},
            "employment_type": {"full-time", "part-time", "contract", "internship", "temporary"},
        }
        unknown_choice = key in options and not (observed | desired) <= options[key]
        result[key] = (
            "unknown"
            if not want or not observed
            else "match"
            if observed.intersection(desired)
            else "unknown"
            if unknown_choice
            else "mismatch"
        )
    result["salary"] = "unknown"
    if p.salary_min is not None and all(
        getattr(p, k) is not None
        and job.get(k) is not None
        and canonical(getattr(p, k)) == canonical(job[k])
        for k in ("currency", "salary_period", "gross")
    ):
        for bound, outcome in (("salary_max", "mismatch"), ("salary_min", "match")):
            try:
                value = float(job[bound])
            except (KeyError, ValueError, TypeError):
                continue
            if (bound == "salary_max" and value < p.salary_min) or (
                bound == "salary_min" and value >= p.salary_min
            ):
                result["salary"] = outcome
                break
    return result


def features(resume, skills, title, required):
    def words(s):
        return set(re.findall(r"[\w+#.-]+", s.casefold()))

    known = set(map(canonical, skills))
    matched = [s for s in required if canonical(s) in known]
    return [
        len(words(title) & words(resume)) / max(1, len(words(title))),
        len(matched) / max(1, len(required)),
        float(bool(required and skills)),
    ], matched


def select(request, classifier, encoder):
    job = request.vacancy.normalized()
    evaluations = []
    need_vectors = classifier["weights"][-1] != 0 or any(
        not r.evidence()[0].hard_skills or not job["skills"] for r in request.resumes
    )
    vectors = (
        encoder.encode_many(
            [job["title"] + "\n" + job["description"], *[r.text for r in request.resumes]]
        )
        if need_vectors
        else [[0.0]] * (len(request.resumes) + 1)
    )
    for resume, vector in zip(request.resumes, vectors[1:], strict=True):
        qual, prefs = resume.evidence()
        values, matched = features(resume.text, qual.hard_skills, job["title"], job["skills"])
        values.append(float(np.dot(vectors[0], vector)))
        active = classifier if qual.hard_skills and job["skills"] else classifier["unstructured"]
        score = float(1 / (1 + np.exp(-np.dot(values, active["weights"]) - active["intercept"])))
        checks = conditions(prefs, job)
        reasons = sorted(k for k in prefs.mandatory if checks[k] == "mismatch")
        if score < active["threshold"]:
            reasons.append("qualification")
        evaluations.append(
            dict(
                resume_id=resume.resume_id,
                qualification_match=score,
                conditions=checks,
                matched_skills=matched,
                unconfirmed_requirements=[s for s in job["skills"] if s not in matched],
                rejection_reasons=reasons,
                relevant=not reasons,
            )
        )
    best = max(
        evaluations,
        key=lambda e: (
            e["relevant"],
            e["qualification_match"],
            sum(x == "match" for x in e["conditions"].values()),
        ),
    )
    return {
        **best,
        "relevance": best["qualification_match"],
        "resume_id": best["resume_id"] if best["relevant"] else None,
        "evaluations": evaluations,
        "model_version": classifier["version"],
    }


def load_classifier():
    return json.loads(files("resumeanalysis").joinpath("classifier.json").read_text())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()
