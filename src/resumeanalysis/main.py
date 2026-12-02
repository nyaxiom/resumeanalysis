"""Async database routes with heavyweight ML delegated to the threadpool."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from resumeanalysis.analysis import (
    AnalysisRequest,
    Job,
    MatchResult,
    Resume,
    VacancyAnalysis,
    digest,
)
from resumeanalysis.config import Settings
from resumeanalysis.cover_letter import ContextTooLong, CoverLetters, InvalidLetter
from resumeanalysis.embeddings import Embeddings
from resumeanalysis.outcomes import Event
from resumeanalysis.pipeline import Pipeline, record
from resumeanalysis.recommender import Recommender, UnknownVacancy
from resumeanalysis.schemas import (
    CoverLetterRequest,
    CoverLetterResponse,
    FeedbackRequest,
    FeedbackResponse,
    RankRequest,
    RankResponse,
)
from resumeanalysis.storage import Storage, StorageUnavailable


def create_app(settings: Settings | None = None, *, embeddings=None, letter_backend=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        storage = Storage(settings.database_url.get_secret_value())
        app.state.recommender = Recommender(
            storage,
            embeddings if embeddings is not None else Embeddings(settings),
            settings,
        )
        app.state.letters = CoverLetters(settings, letter_backend)
        app.state.pipeline = Pipeline(app.state.recommender.embeddings, app.state.letters, settings)
        app.state.storage = storage
        try:
            yield
        finally:
            await storage.close()

    app = FastAPI(title="ResumeAnalysis", version="0.4.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()
                ]
            },
        )

    @app.post("/rank", response_model=RankResponse)
    async def rank(request: RankRequest):
        try:
            return await app.state.recommender.rank(request)
        except StorageUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        except (OSError, RuntimeError, ValueError):
            raise HTTPException(
                503, "Ranking unavailable; check model assets and storage"
            ) from None

    @app.post("/feedback", response_model=FeedbackResponse)
    async def feedback(request: FeedbackRequest):
        try:
            return await app.state.recommender.feedback(request)
        except UnknownVacancy as exc:
            raise HTTPException(404, str(exc)) from None
        except StorageUnavailable as exc:
            raise HTTPException(503, str(exc)) from None
        except (OSError, RuntimeError, ValueError):
            raise HTTPException(
                503, "Feedback unavailable; check model assets and storage"
            ) from None

    @app.post("/generate-cover-letter", response_model=CoverLetterResponse)
    def cover_letter(request: CoverLetterRequest):
        try:
            return CoverLetterResponse(cover_letter=app.state.letters.generate(request))
        except ContextTooLong as exc:
            raise HTTPException(422, str(exc)) from None
        except InvalidLetter as exc:
            raise HTTPException(502, str(exc)) from None
        except (OSError, RuntimeError, ValueError, ImportError):
            raise HTTPException(
                503, "Gemma unavailable; check model assets and configuration"
            ) from None

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        try:
            async with app.state.storage.sessions() as session:
                await session.execute(text("SELECT generation_id FROM ml_generations LIMIT 0"))
        except (SQLAlchemyError, OSError):
            raise HTTPException(503, "Database or migrations unavailable") from None
        return {"database": "ready", "generation": "lazy"}

    @app.get("/models/version")
    def versions():
        return {
            "classifier": app.state.pipeline.classifier["version"],
            "generator": settings.gemma_model,
            "revision": settings.gemma_revision,
            "adapter": getattr(app.state.letters.backend, "adapter", None),
            "configured_adapter": settings.adapter_revision,
        }

    @app.post("/parse-resume")
    def parse_resume(resume: Resume):
        q, p = resume.evidence()
        return {
            "resume_id": resume.resume_id,
            "version": digest(resume.text),
            "qualification": q,
            "preferences": p,
        }

    @app.post("/match", response_model=MatchResult)
    def match(request: AnalysisRequest):
        try:
            return app.state.pipeline.match(request)
        except (RuntimeError, ValueError, OSError):
            raise HTTPException(503, "Matching model unavailable") from None

    @app.post("/summarize")
    def summarize(job: Job):
        try:
            return {"summary": app.state.pipeline.summarize(job)}
        except (ValueError, RuntimeError, OSError, ImportError):
            raise HTTPException(502, "Summary unavailable or unsupported") from None

    @app.post("/analyze", response_model=VacancyAnalysis)
    async def analyze(request: AnalysisRequest):
        try:
            result, gen = await run_in_threadpool(app.state.pipeline.analyze, request)
            if gen is not None:
                async with app.state.storage.sessions.begin() as session:
                    session.add(gen)
            return result
        except SQLAlchemyError:
            raise HTTPException(503, "Unable to persist generation") from None
        except (ValueError, RuntimeError, OSError, ImportError):
            raise HTTPException(502, "Analysis unavailable or unsupported generation") from None

    @app.post("/applications/events")
    async def events(event: Event):
        try:
            async with app.state.storage.sessions.begin() as session:
                return await record(
                    session, event, settings.observation_days, settings.reward_policy
                )
        except LookupError:
            raise HTTPException(404, "Unknown generation") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except (SQLAlchemyError, OSError):
            raise HTTPException(503, "Outcome storage unavailable") from None

    return app


app = create_app()
