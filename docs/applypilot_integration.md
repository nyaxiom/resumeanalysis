# ApplyPilot integration contract

ResumeAnalysis was inspected at `7b9959fb0eaabc8c3863bfce57c0c8b861b6cddb`. Its existing FastAPI routes, per-user River replay, embeddings, generation guards and PostgreSQL 16 tests remain in place. The analysis pipeline has no dependency on River reactions.

The backend audit used `b7c1871b4fccc7460f9e8e742511d057c2d1ac9e`, including the merged ingestion work. It contains a vacancy fetcher, source-specific HTML enrichment, link and vacancy models, mail repositories and a reply classifier. Available ORM classes go beyond the two checked-in migration files. The inspected DTO file places a future import after ordinary imports, which prevents importing it directly in Python. This service communicates using JSON. [Backend source](https://github.com/zvictor12/pet_proj/tree/b7c1871b4fccc7460f9e8e742511d057c2d1ac9e)

## Mapping

| Producer field | Consumer behavior |
|---|---|
| Link domain and vacancy_id | Send both as strings. Regional HH subdomains normalize to hh.ru. Other domains retain their identity. |
| VacancyDescDTO and VacancyDescDTOEnriched | Send title, organization, organization_url, location, dates, salary, employment_type, description_plain, description_html and enrichment. A supplied plain description is preferred. HTML-only bodies are reduced to visible text. |
| HH enrichment | Skills, experience, employment type, work schedule, working hours, work format, salary, inclusive tags and canonical URL survive normalization. Explicit top-level fields take priority. |
| Habr enrichment | Specialization, company industry/accreditation, precise posting date and canonical URL survive in the snapshot. |
| Resume | Supply a stable integer resume_id and text for each version. Optional qualification and preferences carry caller-confirmed facts. Explicit fields override parsed fields. |
| Identity and sending | ApplyPilot authenticates users, owns resumes, review/edit/send actions, mail and application IDs. Use stable opaque user_id and application_id values. |
| Result | relevant, relevance, nullable integer resume_id, summary, cover_letter, generation_id, model_version, adapter_version, per-resume evidence, work conditions and reasons. No matching resume yields a null ID and letter. |

`Pipeline.match`, `summarize` and `analyze` are transport-independent. Direct callers must persist the Generation returned by analyze before acknowledging a draft. HTTP does so transactionally. An ApplyPilot InferenceClient.process implementation must resolve the user's resumes and source identity, post AnalysisRequest to /analyze, and deserialize VacancyAnalysis. A remote worker can implement the same boundary with authenticated transport. A later Kafka envelope could carry a schema version, request ID, authenticated caller and the same DTO. Topic names, retries and deduplication for analysis requests need joint agreement. Retrying /analyze may create another draft. Only one generation can be attributed to a given user/application.

## Feedback and ownership

Post /applications/events with a stable event_id, generation_id, user_id, application_id, status and timezone-aware occurred timestamp. A sent event requires the exact submitted text. Explicit consent_to_training on that event defaults to false. Subsequent replies use the same attribution. A replay with the same ID and body is idempotent. Conflicts return 409, unknown generations 404. Attach ai_filter_passed and human_filter_passed only when independently observed. The caller owns authorization for those observations.

Map backend ReplyKind values reject → rejected, test_task → test_task, interview → interview, offer → offer and unknown → unknown. The same generation can receive multiple replies. The service computes one current reward from immutable events. Mail content is unnecessary.

```json
{"event_id":"mailbox-event-42","user_id":"user-1","application_id":"application-7","generation_id":"00000000-0000-0000-0000-000000000001","status":"interview","occurred":"2026-01-13T10:00:00Z"}
```

ML owns ml_generations, ml_application_bindings, ml_application_events and ml_training_runs alongside its existing ml_users, ml_vacancies and ml_feedback. All migrations use ml_alembic_version. Snapshots contain sensitive original and parsed resume/job data, generated text and, for sampled actions, reconstructable token IDs. Local database access, backups and retention need the same protection as resumes. The parsing cache is bounded, process-local and keyed by exact source text. Resume hashes and parsed versions are also captured for generated applications. Workers share no mutable model or cache. Keep the training worker on the authorized local data boundary. Consent to a local training run does not grant permission for centralized export.

## Backend changes needed

1. Ensure the merged ingestion code imports successfully, migrate its vacancy/link tables and verify that fetched vacancies expose usable text.
2. Implement the user-aware InferenceClient and persist selected resume/version, generation ID, application ID, actual sent content and timestamp together. Choose a generation only after user confirmation.
3. Correlate replies with the sent application. Deduplicate source mail events, propagate stable IDs and consent, and avoid assigning ambiguous replies.
4. Agree on deletion/retention, service authentication, observation windows and human review. Any sharing across user installations needs a separate consent and data-minimization design. Kafka and a production backend-to-service end-to-end run remain outstanding.
