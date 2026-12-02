# Third-party notices

ResumeAnalysis's original source remains MIT; see [LICENSE](LICENSE).
This does not replace the terms of third-party source, libraries, or model weights.
The minimal service uses the components below. No dataset, skill taxonomy, or
pretrained model weights are distributed in this repository or its wheel.

## Reused third-party source

The JSON input-boundary helper and input-boundary rules in
[`prompts.py`](src/resumeanalysis/prompts.py) are adapted from
`wihlarkop/applykit`, commit `002360a6d5af14f9eeedae29934291fc95b22f97`,
`backend/app/services/prompts.py`.

**Copyright (c) 2026 ApplyKit Contributors.** Licensed under MIT.
The original copyright and complete permission/disclaimer text are retained in
[LICENSES/cover_letters/applykit-LICENSE.txt](LICENSES/cover_letters/applykit-LICENSE.txt).
The source header remains. This version keeps only the input encoding helper and
boundary rules; the new resume-only cover-letter prompt is authored for this service.
No ApplyKit web application, database, or provider abstraction is included.

E5 pooling/chunking and Qwen inference were adapted from this repository's existing
MIT implementation. River, Transformers, FastAPI, and other libraries are imported
as dependencies, not copied into the source tree.

## Models

| Model | Pinned revision | Declared license and notices |
|---|---|---|
| [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | Model card declares MIT; see limitation below |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0; [original license](LICENSES/cover_letters/qwen-4b-LICENSE.txt) |

The earlier audit found no standalone E5 LICENSE/NOTICE or asset-specific copyright
notice at the pinned revision. Confirm the appropriate notice and tokenizer/model
rights before redistributing those assets; the application's MIT license does not
supply missing upstream attribution. No rights holder is inferred from a username.
The service downloads weights separately or loads operator-supplied local snapshots.
Changing model IDs requires reviewing the replacement model's own terms. Keep model
cards, licenses, and any upstream NOTICE files with redistributed model assets.
The packaged classifier.json contains aggregate logistic-regression coefficients fitted on synthetic matching pairs.

## Libraries

Exact versions, platform conditions, artifact hashes, and transitive dependencies
are recorded in [uv.lock](uv.lock). Existing complete upstream notice bundles remain
unchanged in `LICENSES/dependencies/` and `LICENSES/online_recommender/`.
New HTTP-stack notices, copied byte-for-byte from installed distribution metadata,
are in [LICENSES/service/](LICENSES/service/) with a provenance/hash inventory.

| Direct runtime dependency | License summary | Notice location |
|---|---|---|
| FastAPI | MIT | `LICENSES/service/fastapi-0.165.0-LICENSE.txt` |
| Uvicorn | BSD-3-Clause | `LICENSES/service/uvicorn-0.54.0-LICENSE.md.txt` |
| Pydantic | MIT | `LICENSES/dependencies/pydantic-2.14.1.txt` |
| NumPy | BSD-3-Clause and bundled component terms | `LICENSES/dependencies/numpy-*.txt` |
| PyTorch | BSD-style and bundled component terms | `LICENSES/dependencies/torch-*.txt` |
| Transformers | Apache-2.0 | `LICENSES/dependencies/transformers-4.57.6.txt` |
| River | BSD-3-Clause | `LICENSES/online_recommender/river-river-0.26.1.dist-info_licenses_LICENSE.txt` |

Starlette, httpx/httpcore (tests), and OpenTelemetry API (a FastAPI transitive
dependency) have complete notices in `LICENSES/service/`. The latter does not add
an exporter or monitoring service. Development tools also retain their original
notices. License labels are summaries, not substitutes for the full texts.

MIT/BSD attribution and disclaimers, Apache license/NOTICE and modification terms,
and applicable bundled-library terms remain required when redistributing software.
Some transitive packages include MPL/LGPL/GPL-with-exception components; review the
actual binaries and distribution method when shipping a complete environment.
CUDA builds require their own binary/license review. Dependencies installed
separately still retain their upstream notices in their distributions.

## PostgreSQL integration

The PostgreSQL integration adds SQLAlchemy 2.0.58 (MIT), asyncpg 0.32.0
(Apache-2.0), Alembic 1.20.1 (MIT), greenlet 3.5.6 (MIT AND PSF-2.0), and
Mako 1.4.3 (MIT). Their complete original distribution notices and the hashes of
those copied files are in [LICENSES/postgres/](LICENSES/postgres/). No upstream
copyright statement has been replaced. These are imported dependencies, not
vendored implementations.

PostgreSQL 16 runs separately under the PostgreSQL License. The test image's
server/package copyright bundle is retained in
[postgresql-16-copyright.txt](LICENSES/postgres/postgresql-16-copyright.txt), with
image/version provenance in `LICENSES/postgres/server.json`. The server and Docker
image are not shipped in the Python package; distributing a complete image also
requires reviewing its other OS and package notices.

`zvictor12/pet_proj` at commit `b7c1871b4fccc7460f9e8e742511d057c2d1ac9e`
was read as an integration reference. No source files were copied from that repo,
and it was not modified.

## Preserved historical notices

The previous notice document is preserved byte-for-byte as
[LICENSES/history/THIRD_PARTY_NOTICES.txt](LICENSES/history/THIRD_PARTY_NOTICES.txt).
Its descriptions, dependency inventory, and old documentation references describe
previous releases, not the current architecture. All pre-existing `LICENSES/`
files remain unchanged, including ResuMatch, Nesta, SkillAlign, SkillSpan, ESCO,
and removed experiment/model dependency attributions. Keeping these records does
not mean those components are still used by the minimal service. Original notices
have not been replaced with project copyright claims.

The root MIT license remains appropriate for original project code. It does not
clear third-party model/data rights or supersede their notice obligations.


## Vacancy analysis and experimental training

Production text generation uses [Google Gemma 4 26B A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52). The pinned card declares Apache-2.0. The multilingual pair experiment uses [mMARCO mMiniLMv2](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825), also declared Apache-2.0. Weights and tokenizers are downloaded separately. Review upstream notices, derivative-weight obligations, training consent and memorization exposure before distributing an adapter.

Classifier coefficients derive from [candidate-matching-synthetic](https://huggingface.co/datasets/michaelozon/candidate-matching-synthetic/tree/178ab864dcad9910c5670d43e4bdbbb901a11f18). The source card declares MIT and attributes the corpus to Michael Ozon. Its synthetic records and dataset card remain outside the package. The comparison uses Qwen-generated English examples and heuristic labels.

The runtime now uses Transformers 5 and huggingface_hub. Optional experiments use PEFT, scikit-learn and PyArrow. Original distribution license files for the locked versions, including upstream notices where present, are in [LICENSES/vacancy_analysis](LICENSES/vacancy_analysis/). PyArrow wheels can contain additional bundled dependencies. Review the installed wheel and transitives when redistributing an environment. Existing notices for earlier releases are retained.
