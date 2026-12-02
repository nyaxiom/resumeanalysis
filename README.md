# ResumeAnalysis

ResumeAnalysis evaluates a vacancy against one or more resumes, selects a resume, summarizes the vacancy and drafts a letter for review. Automatic matching works on the first request. PostgreSQL stores generation snapshots and subsequent application events. The legacy River interest ranker remains available through its original API.

The packaged matching coefficients were trained on English synthetic pairs. A Russian HH or Habr production accuracy estimate requires an independent human-labelled benchmark. Full-size Gemma inference and remote adapter deployment require separate qualification. See [experiments and limitations](docs/vacancy_analysis.md) and the [ApplyPilot contract](docs/applypilot_integration.md).

## Install and run

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) are supported. A PostgreSQL
16 database is required. For a fresh local development database:

```bash
read -r -s -p 'Local PostgreSQL password: ' POSTGRES_PASSWORD
export POSTGRES_PASSWORD
docker run --detach --name resumeanalysis-postgres \
  --publish 127.0.0.1:5432:5432 \
  --env POSTGRES_USER=resumeanalysis --env POSTGRES_DB=resumeanalysis \
  --env POSTGRES_PASSWORD --volume resumeanalysis-pg-data:/var/lib/postgresql/data \
  postgres:16
docker exec resumeanalysis-postgres pg_isready -U resumeanalysis -d resumeanalysis
```

Wait for `accepting connections`. This example creates a new named volume and
leaves existing databases alone. If port 5432 is already occupied, change the
published host port and the URL accordingly. Reuse an existing PostgreSQL 16
instance if available; a separate ML database on that instance is recommended.
Copy `.env.example` only when no `.env` exists, then edit it. Set
`RESUMEANALYSIS_DATABASE_URL` to the database you created, including its username
and password. Percent-encode special characters in URL credentials. Never commit
credentials; production should use your existing secret-delivery mechanism.

```bash
uv sync --frozen --extra dev --extra training
test -e .env || cp .env.example .env
# Edit .env as needed; load it into the shell explicitly.
set -a
. ./.env
set +a
uv run --frozen alembic upgrade head
uv run --frozen alembic current
uv run --frozen uvicorn resumeanalysis.main:app --host 127.0.0.1 --port 8000 --workers 1
```

`.env` is a local shell configuration file and is not read automatically. Do not
commit it. Interactive API documentation is at `http://127.0.0.1:8000/docs`.
Apply migrations once before starting application workers. FastAPI never creates
tables or applies migrations; it initializes an async SQLAlchemy pool and disposes
it on shutdown. The initial migration creates only `ml_users`, `ml_vacancies`, and
`ml_feedback`, with a separate `ml_alembic_version` revision table. Repeating
`alembic upgrade head` is safe. No pretrained model is loaded at startup.
The first request that needs a model loads it. With default settings, Transformers
downloads the pinned revision from Hugging Face into its cache. Subsequent starts
reuse that cache. Weights are never included in Git or the Python package.

Use the pinned multilingual E5 for unstructured pairs. To use a complete existing E5 snapshot, set `RESUMEANALYSIS_E5_LOCAL_PATH`. Gemma uses the Hugging Face cache. Set `HF_HOME` before downloading, then use `HF_HUB_OFFLINE=1` for offline operation. CPU PyTorch is locked. A deployment using CUDA requires a compatible PyTorch build. The full 26B-parameter model needs roughly 52 GB for BF16 weights alone, plus runtime memory. Four active billion parameters do not reduce the full weight footprint to 4B. Experimental NF4 additionally requires a supported CUDA/bitsandbytes installation.

## Standalone manual check

In a second terminal, call the running service. The following request uses the packaged classifier and needs neither generation nor feedback.

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/ready
cat >/tmp/resumeanalysis-request.json <<'JSON'
{"user_id":"manual","vacancy":{"domain":"spb.hh.ru","vacancy_id":"example-1","title":"Developer","description_plain":"Build Python APIs.","enrichment":{"skills":["Python"]}},"resumes":[{"resume_id":1,"text":"Role: Accountant\nSkills: Payroll"},{"resume_id":2,"text":"Role: Developer\nSkills: Python"}]}
JSON
curl --fail-with-body -sS localhost:8000/match -H 'Content-Type: application/json' \
  --data-binary @/tmp/resumeanalysis-request.json | python -m json.tool
```

Expect resume 2 and `Python` in `matched_skills`. Removing the job skills exercises E5. With Gemma provisioned, post the same body to `/analyze` for a summary and a reviewed letter candidate. This call records a generation locally. Use `GET /models/version` to inspect the model pins. `/ready` checks migrated storage and reports lazy generation. It does not preflight full-size inference.

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /ready`, `GET /models/version` | Liveness, database readiness, model identity |
| `POST /parse-resume` | Extract qualification and preferences, return a text hash |
| `POST /match` | Score all resumes, explain requirements and constraints |
| `POST /summarize` | Validate short source quotations produced by base Gemma |
| `POST /analyze` | Match, summarize, draft when relevant, persist generation with ID |
| `POST /applications/events` | Record a send or employer outcome against one generation |
| `POST /generate-cover-letter` | Existing direct draft-only contract |
| `POST /rank`, `POST /feedback` | Existing optional E5/River vacancy-interest ranking and corrections |

Open `http://127.0.0.1:8000/docs` for request schemas. Run on loopback or behind an authenticated service gateway. ApplyPilot supplies trusted user and application identities. The service never sends applications or fetches mail.

## Tests

```bash
uv sync --frozen --extra dev --extra training
uv run --frozen ruff check .
uv run --frozen ruff format --check .
HF_HUB_OFFLINE=1 uv run --frozen pytest -q -m 'not integration'
uv build
```

Run real PostgreSQL integration tests against a disposable test instance:

```bash
docker run --detach --name resumeanalysis-pg-test \
  --publish 127.0.0.1:55432:5432 \
  --env POSTGRES_USER=resumeanalysis_test --env POSTGRES_DB=resumeanalysis_test \
  --env POSTGRES_HOST_AUTH_METHOD=trust postgres:16
docker exec resumeanalysis-pg-test pg_isready -U resumeanalysis_test -d resumeanalysis_test
export RESUMEANALYSIS_TEST_DATABASE_URL=postgresql+asyncpg://resumeanalysis_test@127.0.0.1:55432/resumeanalysis_test
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen pytest -q
```

The trust-auth example is exclusively for an isolated local test container with
no real user data. Test credentials need permission to create/drop databases.
The fixture accepts only a `resumeanalysis_test...` database on PostgreSQL 16,
creates a fresh randomly named database for each integration test, applies real
Alembic migrations, and drops only that generated test database afterwards. It
never clears the database supplied in the URL. With no test URL, integration
tests are explicitly skipped; SQLite is never used as a substitute. CI supplies
PostgreSQL 16 and runs the full suite on Python 3.11 and 3.12.

To exercise a real pretrained model, run the corresponding command on a provisioned host. The Gemma check invokes both the summary and letter paths. Configure its device and dtype in the shell first.

```bash
RESUMEANALYSIS_TEST_E5=1 uv run --frozen pytest -q tests/test_real_models.py -k pinned_e5
RESUMEANALYSIS_TEST_GEMMA=1 uv run --frozen pytest -q tests/test_real_models.py -k production_gemma
```

The [experiment report](docs/vacancy_analysis.md) covers data preparation, classifier training, delayed rewards, adapter training, validation and rollback. The application source is MIT. Model, library and dataset terms are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
