import json
from datetime import datetime, timedelta, timezone

import pytest
from conftest import FakeEmbeddings
from fastapi.testclient import TestClient

from resumeanalysis.analysis import AnalysisRequest, load_classifier, select
from resumeanalysis.main import create_app
from resumeanalysis.outcomes import Event, outcome


def request():
    return AnalysisRequest.model_validate(
        {
            "user_id": "u",
            "vacancy": {
                "vacancy_id": "1",
                "domain": "spb.hh.ru",
                "title": "Developer",
                "description_plain": "Build Python services.",
                "salary_max": 80,
                "currency": "USD",
                "salary_period": "hour",
                "gross": True,
                "enrichment": {
                    "skills": ["Python"],
                    "work_format": "remote",
                    "custom": "preserved",
                },
            },
            "resumes": [
                {"resume_id": 1, "text": "Role: sales\nSkills: Sales"},
                {"resume_id": 2, "text": "Role: Developer\nSkills: Python"},
            ],
        }
    )


def test_select_and_filters():
    r = request()
    assert r.vacancy.normalized()["domain"] == "hh.ru"
    assert r.vacancy.normalized()["custom"] == "preserved"
    assert select(r, load_classifier(), None)["resume_id"] == 2
    p = r.resumes[1].preferences
    p.mandatory = {"salary", "work_format"}
    p.work_format = ["onsite"]
    p.salary_min = 100
    p.currency = "USD"
    p.gross = True
    p.salary_period = "hour"
    match = select(r, load_classifier(), None)
    assert match["resume_id"] is None
    assert set(match["evaluations"][1]["rejection_reasons"]) == p.mandatory
    p.currency = "EUR"
    assert select(r, load_classifier(), None)["evaluations"][1]["conditions"]["salary"] == "unknown"
    r.vacancy.domain = "jobs.example"
    assert r.vacancy.normalized()["domain"] == "jobs.example"


def test_delayed_reward():
    now = datetime.now(timezone.utc)
    e = Event(
        event_id="1",
        user_id="u",
        generation_id="a" * 36,
        application_id="a",
        status="sent",
        sent_letter="letter",
        consent_to_training=True,
        occurred=now,
    )
    assert outcome([e], "letter", now, 30)["reward"] is None
    later = now + timedelta(days=33)
    assert outcome([e], "letter", later, 30)["status"] == "timeout"
    reply = e.model_copy(update={"status": "interview", "occurred": later, "event_id": "2"})
    assert outcome([e, reply], "letter", later, 30) == dict(
        status="interview", reward=1.0, eligible=True, within_window=False
    )
    assert not outcome([e, reply], "original", later, 30)["eligible"]


@pytest.mark.integration
def test_analyze_event_roundtrip(db_settings):
    class Backend:
        def complete(self, messages, *, letter=False):
            if "excerpts" in messages[0]["content"]:
                return json.dumps({"excerpts": ["Build Python services."]}), {}
            return "I use Python.", {"stochastic": True}

    with TestClient(
        create_app(db_settings, embeddings=FakeEmbeddings(), letter_backend=Backend())
    ) as client:
        response = client.post("/analyze", json=request().model_dump(mode="json"))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["resume_id"] == 2 and result["cover_letter"] == "I use Python."
        event = dict(
            event_id="send",
            application_id="app",
            user_id="u",
            generation_id=result["generation_id"],
            status="sent",
            consent_to_training=True,
            sent_letter=result["cover_letter"],
            occurred=datetime.now(timezone.utc).isoformat(),
        )
        assert client.post("/applications/events", json=event).json()["recorded"]
        assert not client.post("/applications/events", json=event).json()["recorded"]
        event.update(event_id="reply", status="interview", sent_letter=None)
        assert client.post("/applications/events", json=event).json()["reward"] == 1.0

        async def training_rows(domain):
            from resumeanalysis.policy_training import cohort

            async with client.app.state.storage.sessions() as session:
                return await cohort(session, 30, domain)

        rows = client.portal.call(training_rows, "hh.ru")
        assert [(r["generation_id"], r["reward"], r["event_ids"]) for r in rows] == [
            (result["generation_id"], 1.0, ["reply", "send"])
        ]
        assert client.portal.call(training_rows, "career.habr.com") == []
        other = client.post("/analyze", json=request().model_dump(mode="json")).json()
        event.update(
            event_id="other",
            generation_id=other["generation_id"],
            occurred=datetime.now(timezone.utc).isoformat(),
        )
        assert client.post("/applications/events", json=event).status_code == 409


def test_true_lora_policy_gradient(tmp_path):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

    from resumeanalysis.policy_training import policy_step

    torch.manual_seed(71)
    model = get_peft_model(
        Gemma4ForConditionalGeneration(
            Gemma4Config(
                text_config=Gemma4TextConfig(
                    vocab_size=24,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    layer_types=["sliding_attention"],
                    vocab_size_per_layer_input=24,
                    hidden_size_per_layer_input=0,
                    enable_moe_block=True,
                    num_experts=2,
                    top_k_experts=1,
                    moe_intermediate_size=16,
                ),
                vision_config=None,
                audio_config=None,
            )
        ),
        LoraConfig(
            r=2,
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
            task_type="CAUSAL_LM",
        ),
    ).eval()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    prompt = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        logp = model(prompt).logits[0, -1].log_softmax(-1)
        action = logp.exp().multinomial(1).item()
    row = dict(
        stochastic=True,
        base="tiny",
        revision="local",
        adapter=None,
        context_ids=prompt[0].tolist(),
        action_ids=[action],
        behavior_logp=[logp[action].item()],
        reward=1.0,
        generation_id="test",
    )
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    policy_step(
        model,
        [row],
        opt,
        min_count=1,
        min_positive=1,
        base="tiny",
        revision="local",
        adapter=None,
        kl_weight=0.01,
    )
    changed = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
    assert changed and all("lora_" in n for n in changed)

    from resumeanalysis.registry import export_config, hashes, verify

    model.peft_config["default"].base_model_name_or_path = "tiny"
    model.save_pretrained(tmp_path, safe_serialization=True, save_embedding_layers=False)
    export_config(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(base="tiny", revision="local", sha256=hashes(tmp_path)))
    )
    verify(tmp_path, "tiny", "local")
    model.load_adapter(tmp_path, "roundtrip", is_trainable=False)
    with torch.no_grad():
        trained = model(prompt).logits
        with model.disable_adapter():
            base = model(prompt).logits
        assert not torch.equal(trained, base)
        model.set_adapter("roundtrip")
        torch.testing.assert_close(model(prompt).logits, trained)
        model.set_adapter("default")
        torch.testing.assert_close(model(prompt).logits, trained)


def test_parse_salary_and_normalize():
    from resumeanalysis.analysis import Job, parse

    _, preferences = parse("Зарплата: от 120 000 ₽ в месяц на руки\nПереезд: нет")
    assert (
        preferences.salary_min,
        preferences.currency,
        preferences.salary_period,
        preferences.gross,
        preferences.relocation,
    ) == (120000, "RUB", "month", False, False)
    job = Job(
        vacancy_id="1",
        domain="hh.ru",
        title="Developer",
        description="Build.",
        salary="от 80 000 до 100 000 ₽ в месяц на руки",
    )
    assert job.normalized()["salary_max"] == 100000


def test_registry_cache_retry_and_rollback(tmp_path, monkeypatch):
    from resumeanalysis import registry

    commits = ["1" * 40, "2" * 40]
    for commit in commits:
        d = tmp_path / commit
        d.mkdir()
        import torch
        from safetensors.torch import save_file

        save_file(
            {
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(
                    2, 4
                )
            },
            d / "adapter_model.safetensors",
        )
        (d / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "base_model_name_or_path": "base",
                    "r": 2,
                    "lora_alpha": 4,
                    "lora_dropout": 0,
                    "bias": "none",
                    "inference_mode": True,
                    "task_type": "CAUSAL_LM",
                    "target_modules": "q_proj",
                }
            )
        )
        (d / "manifest.json").write_text(
            json.dumps({"base": "base", "revision": "rev", "sha256": registry.hashes(d)})
        )
    calls = []

    def fetch(repo, revision, local_files_only, **kwargs):
        calls.append(local_files_only)
        if len(calls) == 1:
            raise OSError("cache miss")
        return str(tmp_path / revision)

    monkeypatch.setattr(registry, "snapshot_download", fetch)
    for pin in [*commits, commits[0]]:
        assert registry.download("repo", pin, "base", "rev") == tmp_path / pin
    assert calls == [True, False, True, True]
    (tmp_path / commits[0] / "adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        registry.download("repo", commits[0], "base", "rev")


def test_registry_requires_paired_validation(tmp_path):
    from resumeanalysis.registry import FILES, HIGHER, LOWER, hashes, validate_review

    for name in FILES:
        (tmp_path / name).write_bytes(b"candidate")
    metrics = {k: (1.0 if k in HIGHER else 0.0) for k in HIGHER | LOWER}
    limits = {
        "min_count": 2,
        "metrics": {k: {"min": 0, "max": 1, "max_regression": 0.05} for k in metrics},
    }
    review = dict(
        holdout_sha256="1" * 64,
        candidate_sha256=hashes(tmp_path),
        sample_count=2,
        base=metrics.copy(),
        previous=metrics.copy(),
        candidate=metrics.copy(),
        previous_commit="2" * 40,
        previous_policy="base",
    )
    assert validate_review(tmp_path, review, limits)["sample_count"] == 2
    review["candidate"]["factuality"] = 0.8
    with pytest.raises(ValueError, match="regression"):
        validate_review(tmp_path, review, limits)


def test_untrusted_summary_must_quote_job(settings):
    from resumeanalysis.cover_letter import CoverLetters
    from resumeanalysis.pipeline import Pipeline

    class Generator:
        def __init__(self, output):
            self.output = output

        def generate(self, messages):
            return self.output

    for text in ("invalid JSON", json.dumps({"excerpts": ["Includes stock options."]})):
        pipeline = Pipeline(None, CoverLetters(settings, Generator(text)), settings)
        with pytest.raises(ValueError):
            pipeline.summarize(request().vacancy)


@pytest.mark.integration
def test_window_rates_against_local_events(db_settings):
    import asyncio
    from runpy import run_path

    from resumeanalysis.models import ApplicationEvent, Generation
    from resumeanalysis.storage import Storage

    report = run_path("experiments/outcome_rates.py")["run"]
    now = datetime.now(timezone.utc)

    async def insert_events():
        store = Storage(db_settings.database_url.get_secret_value())
        try:
            async with store.sessions.begin() as session:
                for gid, days in (("mature", 40), ("immature", 1)):
                    session.add(
                        Generation(
                            generation_id=gid,
                            user_id="test",
                            created=now - timedelta(days=days),
                            payload={"normalized": {"domain": "hh.ru"}, "trace": {"adapter": None}},
                        )
                    )
                    await session.flush()
                    for status, offset in (
                        ("sent", 0),
                        ("test_task", 1),
                        ("interview", 2),
                        ("offer", 35),
                    ):
                        session.add(
                            ApplicationEvent(
                                generation_id=gid,
                                event_id=gid + status,
                                payload={
                                    "status": status,
                                    "occurred": (now - timedelta(days=days - offset)).isoformat(),
                                },
                            )
                        )
        finally:
            await store.close()
        return await report(db_settings, now)

    data = asyncio.run(insert_events())
    assert {row["domain"] for row in data} == {None, "hh.ru"}
    assert all(
        row["mature_sent"] == 1
        and row["immature"] == 1
        and row["positive_rate"] == 1
        and row["interview_rate"] == 1
        and row["offer_rate"] == 0
        for row in data
    )
