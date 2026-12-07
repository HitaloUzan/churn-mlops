# Architecture Decision Records

## ADR-001: Pipeline logic copied from Project 1, not imported across repos

`src/pipeline/{ingest,clean,features}.py` are the same files as
[churn-pipeline](https://github.com/HitaloUzan/churn-pipeline), copied rather than
imported as a cross-repo dependency. The roadmap requires each portfolio project to be
an independent Git repository ("Cada projeto é um repositório Git independente") — a
cross-repo import would violate that, and for a portfolio-scope project a private
package registry is more infrastructure than the demonstration needs. The trade-off
(a bugfix in Project 1's cleaning logic wouldn't automatically propagate here) is
explicitly accepted, not hidden.

## ADR-002: MLflow aliases, not stages

`set_registered_model_alias` is used throughout (`champion` / `challenger`), not
`transition_model_version_stage`. Both exist in MLflow 3.15.1, but stages are the
older, deprecated mechanism — aliases are what MLflow's own current documentation
recommends. Mapping to the roadmap's vocabulary: `champion` = "production" (the model
actually serving `/predict`), `challenger` = "staging" (a candidate that hasn't beaten
the champion yet).

## ADR-003: Fixed three-way split — eval_holdout / reference / current_raw

Every script in this project (`src/mlops/data_splits.py`) uses the same split, seeded
once: 20% carved out as `eval_holdout` and **never trained on** — the one constant
yardstick every model version is scored against — then the remaining 80% splits into
`reference` (what the "already deployed" model trains on) and `current_raw` (held-out
data simulating what arrives after deploy). `monitoring/simulate_drift.py` optionally
perturbs `current_raw` into `current_drifted`. Without a fixed, shared eval set,
comparing champion vs. candidate metrics wouldn't mean anything — they'd each be
scored on different data.

## ADR-004: cloudpickle serialization, not MLflow's default (skops)

`mlflow.sklearn.log_model` defaults to `skops`, a serialization format designed to be
safer than pickle against arbitrary code execution on load. It rejected this project's
model outright: `add_business_features` (a custom `FunctionTransformer` callable) and
XGBoost's `Booster`/`XGBClassifier` aren't in skops' default trusted-type allowlist,
and it refuses to serialize them without an explicit trust list. `cloudpickle` was
used instead — the trade-off (cloudpickle can execute arbitrary code on
deserialization, which matters for models loaded from an untrusted source) is
acceptable here because this is a single-operator local registry, not a multi-tenant
serving platform loading arbitrary third-party models.

## ADR-005: Importance-weighted drift trigger, not a blanket "% of columns" threshold

Verified empirically, not assumed: a naive "retrain if ≥30% of columns show
significant drift" threshold **failed to catch a real, deliberately injected drift**
in testing. The simulation shifted exactly 3 of 19 feature columns (`Contract`,
`tenure`, `MonthlyCharges`) — precisely Project 1's top SHAP features — but 3/19 ≈
15.8%, under any reasonable blanket threshold, even though those 3 columns are the
ones the model actually depends on most. `src/monitoring/drift.py` now triggers
retraining if **either** the blanket share crosses the threshold **or** any of a
short list of critical features (drawn from Project 1's `shap_top_features.json`)
individually drifts past its own per-column threshold. This is the single most
important finding of this project: a monitoring system that treats every column as
equally important will miss the drift that actually matters.

## ADR-006: Promotion requires strictly better recall — ties don't promote

`src/mlops/governance.py::promote_if_better` promotes only if
`candidate_metric > champion_metric` (strict inequality) on `recall` — the same
priority metric Project 1 optimized for (a missed churner costs more than a false
positive). A tie keeps the existing champion; "no worse" is not the bar, "better" is.
**Superseded by ADR-011** for the case where a champion exists: the strict point
comparison is kept only as the fallback when paired predictions aren't available.

## ADR-007: MLflow registry state (mlflow.db, mlruns/) is NOT committed — unlike
## Projects 1–3's trained-model artifacts

The first version of this ADR argued for committing `mlflow.db`/`mlruns/`, matching
the trained-model artifacts committed in Projects 1–3. That was wrong, and the
mistake shipped before being caught: the initial push to GitHub broke CI immediately
(`test_health` and `test_predict_returns_valid_response` failed with "No 'champion'
model found") — the exact same bug described in ADR-009, just discovered on the
Linux CI runner instead of in Docker first. MLflow's local file store bakes an
**absolute path**, resolved at the moment a run is logged, into every artifact
reference (`file:C:/Users/Hitalo Uzan/.../mlruns/1/<run_id>/artifacts`) — that
reference is meaningless on any other machine, including GitHub's runner, including
another contributor's clone. Unlike a `.joblib` file (a self-contained blob), MLflow's
registry state is inherently tied to the filesystem path of the machine that created
it, so "commit it for reproducibility" doesn't hold the way it did for Projects 1–3.
`mlflow.db`/`mlruns/` are now gitignored; CI, Docker, and local dev all generate the
registry fresh via `python -m src.mlops.train && python -m src.mlops.pipeline` — one
consistent, actually-correct behavior instead of a snapshot that only worked on the
machine that made it.

## ADR-008: The "observability dashboard" is MLflow's own UI plus a small API — not a rebuilt frontend

The roadmap asks for a "dashboard de observabilidade" showing model performance
history. Rather than reimplementing a UI MLflow already ships
(`mlflow ui --backend-store-uri sqlite:///mlflow.db`, which browses every run, metric,
and registered version out of the box), this project exposes the same registry state
programmatically via `GET /model-history` and `GET /drift-status` — useful for
integrating into another system, while `mlflow ui` remains the actual dashboard for a
human. Building a custom frontend to duplicate MLflow's own UI would be effort spent
re-deriving a tool that already exists, which project 5 is a much better showcase for.

## ADR-009: Docker trains fresh inside the container — doesn't copy a host-built mlflow.db

Same root cause as ADR-007, found first here: MLflow's SQLite backend stores each
run's `artifact_uri` as an **absolute path resolved at the moment the run was
logged** — a locally-generated `mlflow.db` had entries like
`file:C:/Users/Hitalo Uzan/OneDrive/.../churn-mlops/mlruns/1/<run_id>/artifacts`,
meaningless inside a Linux container (and, it turned out, meaningless on GitHub's CI
runner too — see ADR-007's postmortem). Copying a host-generated `mlflow.db` and
`mlruns/` into the image verbatim would build successfully and then fail at
`/predict` time with a "model file not found" error — a bug that a build-succeeded
CI check would not catch on its own. Instead, `Dockerfile`'s `trainer` stage runs
`src.mlops.train` and `src.mlops.pipeline` **inside the container**, so every stored
path is `/app/mlruns/...` and self-consistent — the same fix `.github/workflows/ci.yml`
applies before running pytest. The final image copies only the resulting
`mlflow.db`/`mlruns/`/`pipeline_run_summary.json` out of the trainer stage, not the
heavier training dependencies (evidently, statsmodels) needed to produce them.

## ADR-010: Python 3.14 as the dev environment

Same situation as the other four projects: only Python 3.14.4 is installed here, and
every dependency (mlflow, evidently, xgboost, scikit-learn, fastapi) resolved
prebuilt `cp314` wheels with no compilation issues. `Dockerfile` uses the matching
`python:3.14-slim` base image.


## ADR-011: Promotion needs a paired-bootstrap CI above zero, not just a higher point estimate

The first recorded run had the candidate *losing* on recall (0.8204 vs. 0.8311). A
later rerun with the exact same pinned dependencies on another machine produced the
opposite (0.8311 vs. 0.8150) and the strict `>` gate promoted it. Both outcomes were
noise: the gap is ~6 customers out of 373 churners in `eval_holdout`.

`governance.paired_bootstrap_delta` now resamples `eval_holdout` rows 2,000 times,
scoring champion and candidate on the *same* resample, and the pipeline promotes only
if the 2.5th percentile of the recall difference exceeds `PROMOTION_MIN_DELTA` (0.0).
Pairing matters: both models err on many of the same customers, so the paired
interval is much tighter than comparing two independent CIs.

For the drift-injected run: delta +0.0161, 95% CI [−0.0055, +0.0382] → not promoted.
Rejected alternatives: a fixed margin (e.g. +0.01) — arbitrary and blind to holdout
size; McNemar's test — answers "do they disagree" rather than "is recall better".
