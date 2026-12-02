"""Explicit, network- and resource-dependent deployment smoke tests."""

import os

import pytest

from resumeanalysis.config import Settings


@pytest.mark.skipif(os.getenv("RESUMEANALYSIS_TEST_E5") != "1", reason="opt-in pretrained E5")
def test_pinned_e5():
    import numpy as np

    from resumeanalysis.embeddings import Embeddings

    model = Embeddings(Settings.from_env())
    vectors = model.encode_many(
        ["Python developer. Build ML systems.", "Sales manager. Manage accounts."]
    )
    assert len(vectors) == 2 and np.isclose(np.linalg.norm(vectors[0]), 1)
    assert not np.allclose(*vectors)


@pytest.mark.skipif(os.getenv("RESUMEANALYSIS_TEST_GEMMA") != "1", reason="opt-in full-size Gemma")
def test_production_gemma():
    from resumeanalysis.analysis import Job
    from resumeanalysis.cover_letter import CoverLetters
    from resumeanalysis.pipeline import Pipeline
    from resumeanalysis.schemas import CoverLetterRequest

    s = Settings.from_env()
    letters = CoverLetters(s)
    pipeline = Pipeline(None, letters, s)
    job = Job(
        vacancy_id="1", domain="example.org", title="Developer", description="Build Python APIs."
    )
    assert "Build Python APIs" in pipeline.summarize(job)
    assert letters.generate(
        CoverLetterRequest(
            resume_text="I build Python APIs.",
            vacancy_title=job.title,
            vacancy_description=job.description,
        )
    )
