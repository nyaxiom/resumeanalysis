# Vacancy analysis implementation and experiment report

## What runs

The service keeps the original migration history, PostgreSQL transaction handling, E5 embedding cache, River preference models, trusted-input boundary prompt and letter output checks. The new path separates a learned pair classifier, explicit work constraints, base-model summarization, letter generation and an offline training worker. The existing /rank, /feedback and direct drafting contracts remain available. The default generator changed from Qwen to pinned Gemma 4 MoE. Direct drafting has no application or training side effects.

The resume parser extracts explicit English/Russian labelled fields. It accepts caller-confirmed structured inputs and preserves unknown values. General free-form prose is available to E5 and the generator. Unlabelled employment histories, negated skills and implicit preferences need further parsing evaluation. The vacancy normalizer accepts HH enrichment and Habr metadata. A salary mismatch requires an upper bound below the candidate minimum and comparable currency, pay period and gross/net basis. A range straddling the minimum is unknown. Geography uses explicit place names and available cities. Ambiguous aliases and relocation feasibility require caller input. Conditions default to soft. A configured mandatory mismatch rejects that resume. Unknown evidence stays visible. Among eligible resumes the service chooses the highest qualification score, then the number of matched conditions and finally input order. Scores are uncalibrated.

The base generator returns JSON excerpts for summarization. The service checks that each quote occurs in the supplied description, then attaches available structured facts. For letters it reuses the original resume-grounded prompt, adds domain and skill evidence, and checks length, markup, contacts and unsupported numbers. These checks cannot verify every skill claim or identify misleading excerpts. Human review before sending remains necessary.

## Matching data audit

| Public source | Inspected data and labels | Rights, quality and decision |
|---|---|---|
| [Vanetik and Kogan](https://github.com/NataliaVanetik/vacancy-resume-matching-dataset) | 65 anonymized DOCX resumes, five vacancies, two human rankings for the first 30 CVs. Relative rankings, no binary class distribution. | GPL-3.0 at repository root. Five job texts originate from data.world. Verify underlying document rights, consent and language coverage before reuse. Cite *Job Vacancy Ranking with Sentence Embeddings, Keywords, and Named Entities*, DOI 10.3390/info14080468. Candidate external ranking benchmark. |
| [cnamuangtoun](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit/tree/08978e21714984bb417547d2c0f9b477f5298163) | English text pairs, 6,241 train and 1,759 test. Counted No/Potential/Good Fit as 3,143/1,556/1,542 on train and 857/444/458 on test. | No card/license at the inspected revision. Provenance, annotator protocol, PII clearance and entity-disjoint splits unverified. Excluded. |
| [med2425 merged](https://huggingface.co/datasets/med2425/resume-job-fit-merged-v1/tree/f46f355acddab1368a7386cbe94d42fd42767d88) | 80,017 train and 13,716 test English examples. Original, generated and synthetic sources, Qwen-assisted labels, three fit classes. | No declared license. Source mixtures can repeat documents and generated examples. Per-class counts, entity overlap and PII clearance unverified. Excluded. |
| [BrainResearchGroup](https://huggingface.co/datasets/BrainResearchGroup/candidate-matching-synthetic/tree/45e73534de4d6e0d86a43855da4404239b4550d0) and [Michael Ozon](https://huggingface.co/datasets/michaelozon/candidate-matching-synthetic/tree/178ab864dcad9910c5670d43e4bdbbb901a11f18) | MIT cards describe 10,000 English synthetic resumes, 2,500 jobs, 75,000 listed pairs, Qwen 2.5 generation and skill-overlap labels. | The mirror points back to Ozon. They are a single source family. Used the pinned Ozon tables. The public positive lists are incomplete, so negatives were constructed explicitly. Template repetition and label circularity limit usefulness. |
| [Multiview Job–Resume Matching](https://github.com/helenaceovic/Multiview-Job-Resume-Matching-with-Contrastive-Learning) | Counted 396 jobs, 3,962 resumes, 3,962 distinct pairs, 1,980 positives and 1,982 negatives. The repository describes parsed, anonymized real documents. | No root LICENSE found. A name field survives in the schema. Unique IDs do not establish semantic uniqueness. Verify rights, anonymization, annotation provenance and language mix before use. Excluded. |
| [Russian resume-job-description-fit](https://huggingface.co/datasets/niktigerbill/resume-job-description-fit-ru/tree/02c9cc1b40e28060be22ea597cee566330324ed6) | 8,000 LLM-translated pairs with the original three labels and split sizes. | Card declares CC BY 4.0 and requests attribution to cnamuangtoun. Original rights are unresolved. Translations would leak across an English-source split. No independent native HH/Habr labels. Excluded. |
| [HH IT vacancies](https://huggingface.co/datasets/trewwxsav/IT_vacancies_from_hh.ru/tree/268402c604e97c9bcc68ce518b4bd12f3f930f22) | Russian job-only CSV. | Card declares Apache-2.0. No corresponding candidates or observed pair labels. Upstream listing rights need review. No matching classes or fit evaluation. |

No private user records entered the matching experiment. Excluded sources have no verified comprehensive PII or duplicate audit. Fit labels describe professional matching and provide no observations about applicant tracking systems, employer responses or interview success.

## Reproduce the matching experiment

From a full Git checkout with the training extra installed, use fresh output directories. The preparation wrapper runs the original source adapter from an immutable Git object, verifies raw hashes, normalizes skills, partitions candidates and vacancies by normalized text hash, and drops cross-partition positive edges before sampling weak negatives. Use --download for a fresh raw snapshot or omit it to reuse a verified download. A shallow checkout needs the commit identified in the wrapper.

```bash
uv sync --frozen --extra training --extra dev
uv run --frozen python experiments/prepare_matching.py data/matching-raw data/matching-first --download
uv run --frozen python experiments/clean_splits.py data/matching-first data/matching-clean
mkdir -p artifacts/matching
uv run --frozen python experiments/train_matching.py data/matching-clean \
  artifacts/matching/classifier.json artifacts/matching/metrics.json
uv run --frozen python experiments/compare_matching.py data/matching-clean artifacts/matching/comparison.json
```

The second pass removes later-split pairs where the resume summary or vacancy description repeats an earlier entity or has word five-shingle Jaccard similarity of at least 0.8. This dropped four validation pairs and one test pair. The clean splits contain 696/146/147 pairs. It does not detect all paraphrases or repeated job-family templates. The original preparation was rerun on the pinned raw files and reproduced the original three SHA-256 split digests.

| Model | Validation macro-F1 |
|---|---:|
| TF-IDF unigram/bigram pair overlap + logistic regression | 0.513 |
| Frozen multilingual E5 cosine + logistic regression | 0.567 |
| mMARCO multilingual XLM-R cross-encoder, fine-tuned final encoder block and classification head | 0.587 |
| Title token overlap and explicit skill coverage + logistic regression | 1.000 |
| Structured features plus E5 + logistic regression | 1.000 |

The structured model won the validation tie by declared candidate order and avoids encoder latency when both skill lists exist. E5 provides the operational fallback for unstructured inputs. An [earlier comparison](../experiments/comparison_results.json) used the original validation split before the five-shingle audit. The cross-encoder used one epoch, seed 42, BCE loss and a 192-token pair budget. Full-document truncation and weak label quality limit this comparison. A CatBoost experiment would need richer verified structured features and better labels to meaningfully distinguish it from the simpler model.

On 147 held-out synthetic pairs the selected model produced 74 true negatives, 73 true positives and zero errors. Accuracy, precision, recall, F1, macro-F1, ROC-AUC and average precision were 1.000. Precision@1 and NDCG@3 were 1.000 on just five candidates who had multiple vacancies and both labels. The batch prediction step took 0.24 ms after feature computation. Peak training process RSS was about 875 MiB. These timings exclude network and full-service inference. [Matching results](../experiments/matching_results.json) and [cross-encoder comparison](../experiments/comparison_filtered.json)

These results primarily show that the classifier recovers the source annotation rule. More pairs generated by that rule provide little evidence about real matching. Before automatic rejection in production, collect independently double-rated native HH/Habr pairs, sample hard borderline cases and missing skills, group evaluations by candidate and job, and reserve a final employer/time-disjoint holdout. Measure recall and false rejection by language, source, seniority and missing-field pattern.

## Generation policy and delayed outcomes

The local generation record includes source and normalized vacancy, chosen resume and version, prompt/messages, model revision, adapter and generated text. A confirmed send contributes the exact sent text. Every event has an immutable event ID, application/generation linkage and occurrence time. A retry is a no-op. Reusing an application for a second generation is rejected by a database uniqueness constraint. The worker computes one outcome per generation as of a fixed cutoff. Updates and event insertion are transactional.

Thirty days is an initial configurable observation window. Pending, timeout, acknowledgements, questions, views and test tasks alone have no terminal interview reward. An interview or offer gives 1, an explicit rejection gives 0. A late success updates the eventual outcome while fixed-window success stays false. The loss uses the eventual observed target. Optional verified AI/human outcomes may be added with explicit weights in RESUMEANALYSIS_REWARD_POLICY. Unknown components receive no weight. Missing stage evidence is never inferred. Only confirmed, exactly unedited, explicitly consented sampled letters are eligible. The chosen reward measures an interview-or-offer proxy.

Training is a single-step contextual bandit. Context is the exact prompt tokens, the action is the generated token sequence including EOS. The behavior policy is the pinned generator plus the letter adapter and full-vocabulary ancestral sampling at recorded temperature. One optimizer step accumulates a mean over the complete batch. Per trajectory the loss is `-(reward - 0.5) * sum(log p(action_t | prefix_t))` plus an optional mean token-level KL to frozen base Gemma on those prefixes. A constant baseline, gradient clipping and same-policy probability replay limit variance and policy drift. Exact model/revision/adapter/dtype/quantization checks and log-probability agreement reject incompatible historical samples. Production is deterministic by default. Enable stochastic exploration explicitly before collecting a training cohort.

The base weights are frozen. The default PEFT targets are q_proj and v_proj within language-model self-attention. The Transformers Gemma4TextExperts gate/up weights are expert parameters rather than ordinary linear modules and are outside this adapter. Configure target regex for a subset of text-attention layers, rank, alpha, dtype, learning rate, KL, clipping and batch accumulation through the worker. Dropout is disabled in eval-mode policy replay. Only text-attention adapters are accepted by the registry. Production and training can be scheduled sequentially on one device.

REINFORCE avoids learning an unvalidated reward model. PPO or GRPO would need comparable alternatives or reliable reward estimates that are unavailable for an individual sent application. The strict on-policy constraint discards data after a policy version changes. Selection into sent/unedited/resolved cohorts, censoring, job attractiveness and candidate qualifications confound employer outcomes. Gradient updates cannot establish a causal improvement. Corrected outcomes are folded into future eligible cohorts. Rebuild from the matching parent checkpoint to rerun a corrected historical update.

```bash
# Use the local, migrated ML database and an immutable parent adapter pin, or base.
uv run --frozen python experiments/train_adapter.py artifacts/adapters/candidate-001 \
  --batch-size 128 --min-count 100 --min-positive 10 --rank 8 --alpha 16 --lr 0.00001 --kl 0.01
```

The thresholds are configurable pilot settings. An undersized cohort stops before model loading. The worker produces a candidate checkpoint, local optimizer state, file digests and a local training manifest with cohort IDs, observed event IDs, cutoff, reward policy and per-example rewards. The run is recorded in ml_training_runs. Use --optimizer-state with the matching parent for continued training. A scheduler may invoke this command periodically in a separate process. Concurrent training and inference require separate memory budgets.

## Validation, rollout and rollback

Create a user-authorized local holdout JSONL with unique opaque id and request fields. Keep entities disjoint from training and choose relevant cases that will produce a letter. Generate with the same prompts and matching configuration for all three variants. Use distinct process invocations for comparable warm inference timings. Fill the null human ratings in the resulting local files after blinded review. Factuality, resume alignment, job relevance, grammar and constraint compliance use a 0–1 scale. Hallucination rate records whether a letter contains an unsupported claim. The script calculates lengths, elapsed time and process RSS or CUDA memory. Inspect failures and domain breakdowns before approval.

```bash
export RESUMEANALYSIS_ADAPTER_REVISION=
uv run --frozen python experiments/evaluate_letters.py generate data/holdout.jsonl data/base-review.json
# Set PREVIOUS_SHA to the immutable last approved HF commit.
RESUMEANALYSIS_ADAPTER_REVISION="$PREVIOUS_SHA" uv run --frozen python experiments/evaluate_letters.py \
  generate data/holdout.jsonl data/previous-review.json
uv run --frozen python experiments/evaluate_letters.py generate data/holdout.jsonl data/candidate-review.json \
  --local-adapter artifacts/adapters/candidate-001
uv run --frozen python experiments/evaluate_letters.py aggregate data/base-review.json \
  data/previous-review.json data/candidate-review.json data/validation.json --previous-commit "$PREVIOUS_SHA"
```

For a first adapter with a base-only production branch, use the identical base review for the previous reference, and the actual production branch head for the concurrency check. Supply a local limits JSON with min_count and a metrics object. Every metric in the evaluation output needs finite min, max and max_regression bounds. A lower hallucination rate, latency, length and memory are preferred in relative gates. Set a minimum length if short drafts are unacceptable. Choose numerical acceptance thresholds before rating. Require factuality and constraint compliance to clear the agreed mandatory thresholds. Aggregation reports domain-specific scores. Long-term deployment evaluation should randomize policy assignment among comparable consented applications, stratify by domain and role, record assignment and follow-up, and compare positive response, interview and offer rates at a fixed horizon with uncertainty intervals.

The operator-only registry CLI resolves main or training to a hash, checks cached files and retries a failed cache read. It verifies the base revision, adapter SHA-256 manifest, PEFT type and allowed LoRA tensors. A trained candidate remains local until an authorized publisher supplies reviewed paired metrics and bounds. The private pre-existing repository and branches are provisioned separately. Publication uses a branch-head compare-and-swap and includes only adapter weights/config, their manifest and aggregate validation. Raw documents, local reviewer notes, trajectories and optimizer state have no upload path. Read and write tokens are separate environment variables. Review memorization and retention for every candidate, including private deployments.

```bash
uv run --frozen python experiments/adapter_registry.py latest
uv run --frozen python experiments/adapter_registry.py latest --training
uv run --frozen python experiments/adapter_registry.py verify "$PREVIOUS_SHA"
# Authorized publisher only, after independent review and authorization:
uv run --frozen python experiments/adapter_registry.py publish artifacts/adapters/candidate-001 \
  data/validation.json data/limits.json --production
```

For rollout, preflight the candidate commit on a replacement worker, exercise a full Gemma request, then route requests to it. The old worker can keep serving during preflight if resources permit. An approved pin resolves once at model load. Roll back by restoring the prior immutable pin and restarting/replacing the worker. There is no HTTP write/admin endpoint. Remote weight publication, full-size Gemma/QLoRA inference and genuine employer-reward training were not performed. Retention/deletion policy, human labels, platform consent, full-size inference capacity and a production traffic switch remain deployment decisions.

## Standalone verification

The service was run over loopback with PostgreSQL 16 and the real pinned E5 snapshot. Health, readiness, model identity and resume parsing returned HTTP 200. Two resumes competed for a Python vacancy. The selected developer scored 0.9931 and the accountant scored 0.0014. Removing both skill lists exercised E5 and returned 0.5126. These are individual smoke observations. The requests used no River reactions. A local worker against an empty application database refused to train before loading Gemma.

The offline integration suite covers application attribution, duplicate sends/replies, confirmed consent, delayed rewards, domain-filtered cohort construction, model orchestration and PostgreSQL migrations. The numerical policy test updates real LoRA parameters on a randomly initialized small Gemma 4 MoE using the production target regex, checks frozen weights and round-trips the adapter. The full-size opt-in generation test needs the pinned snapshot provisioned on the inference host. The final run with PostgreSQL 16 and the real E5 test enabled passed 72 tests. The one skipped test was full-size Gemma inference. Ruff, the frozen lockfile check, wheel and source distribution builds passed. The built wheel contains the matching coefficients and no pretrained checkpoints.

For descriptive fixed-window rates, run the local query below. It groups mature confirmed sends by normalized domain and adapter, and gives an overall denominator. Positive means an observed test task, interview or offer. Interview and offer rates each count only their explicit events. An application with incomplete follow-up contributes to the immature count. These are cohort observations, and the denominator includes edited sends. There were no real employer data for a rate or A/B estimate in this run.

```bash
uv run --frozen python experiments/outcome_rates.py
```
