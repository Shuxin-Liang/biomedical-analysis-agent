# Project 4 · Biomedical Analysis Agent

Project 4 profiles a local dataset, interprets a natural-language objective, retrieves scholarly evidence before execution, selects computational tools, and saves the plan, decisions and report. Earlier project implementations remain behind domain-named interfaces for dimension reduction, generative modeling, and multimodal learning.

## Code architecture

```text
Biomedical Analysis Agent
├── Orchestrator                         project4/orchestrator.py
├── Skills                               project4/skills/
│   ├── understanding-data
│   ├── understanding-task
│   ├── analysis-planning
│   ├── method-evaluation
│   └── scientific-reporting
├── Knowledge Tools                      project4/knowledge_tools/
│   ├── literature-search
│   ├── paper-retrieval
│   └── evidence-extraction
├── Computational Tools                  project4/computational_tools/
│   ├── preprocessing
│   ├── dimension-reduction
│   ├── generative-modeling
│   ├── multimodal-learning
│   └── evaluation-metrics
└── Shared Analysis State                project4/shared_analysis_state.py
```

Python module names use underscores, for example `understanding_data.py`. The old `workflow`, `state`, and project-numbered packages remain as compatibility and implementation layers so archived runs, replay cases, and commands continue to work; new orchestration imports use the domain-named interfaces above.

## Run an analysis

Use Python 3.12 from this folder. Install the appropriate PyTorch build separately if your machine needs one. Set `OPENAI_API_KEY` in your environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m project4 --data data/counts.npz \
  --goal "Learn a count-data representation and visualize the learned embedding" \
  --out runs/count-embedding

python -m project4 --data data/paired/counts.h5 \
  --goal "Predict RNA from ATAC and prioritize validation expression MSE" \
  --out runs/atac-to-rna
```

| Input | Available analyses |
| --- | --- |
| CSV, NPZ with a numeric `matrix`, or SciPy sparse NPZ | Adaptive Project 1 exploratory dimensionality reduction. |
| NPZ with `train_counts`, `val_counts`, `test_counts` and unique `gene_names` | Count generation, imputation, anomaly scoring, VAE embeddings, predictive intervals and class balancing with labels. Observed counts must be nonnegative integers. |
| NPZ with `train_images`, `val_images`, `test_images` | The corresponding image workflows for 28×28 grayscale or RGB images in NHWC order. Generation requires complete uint8 inputs. |
| Paired 10x HDF5 file or directory with `counts.h5` and optional `qc.csv` | ATAC-to-RNA expression and RNA-reference cell type prediction. Supply a tissue-appropriate `--markers` dictionary for cell type analyses. |
| Visium folder with `Visium/gene_exp`, `Visium/coord`, `Visium/image`, and `slide_donors.csv` | Histology-to-RNA expression and joint spatial clustering with optional annotations. At least three donors are needed. |

For P2 class balancing, include `train_labels`, `val_labels`, and `test_labels`. P2 trusts supplied partitions, so split by the relevant independent unit before building the NPZ. For P3 Visium, `slide_donors.csv` has `slide,donor` and optionally `stem`. Coordinate CSVs require `xaxis`, `yaxis`, and `r`. Region annotations under `annotation/<stem>_anno.csv` enable region-scored clustering. The CLIP encoder may download weights on the first use. `--image-cache` reuses the feature cache.

Multimodal learning uses the available methods in `configs/submission.yaml`. To enable its native scPair and scPairing adapters, install `requirements-native.txt` and run `python -m mmagent setup-native`. The PBMC workflow can run with Ridge when native checkouts are unavailable. Image-generation FID may download its feature weights. `--max-epochs` and `--train-seconds` limit generative-model candidates. Multimodal epoch and patience bounds come from the adapter and configuration.

## How a run makes decisions

1. Inspect the input and record a dataset profile. Select tasks within the available specialists' capabilities.
2. Generate scholarly queries, retrieve abstracts or metadata through Crossref and arXiv, and validate short evidence excerpts. `--paper-cache` reuses results, `--offline-literature` reads only cached records, and `--papers-file` loads supplied records. These options govern literature retrieval. Live model calls still require an API key.
3. Pass the evidence to analysis planning before training. Record paper IDs for candidate choices, evaluation and preprocessing when supported. Count generation can predeclare one of its three measured errors or use a Pareto comparison. Image generation uses FID. Generative-model data preparation uses its existing adapter rules. Multimodal learning can select preprocessing overrides within its allowed range.
4. Train and select on validation. Evaluate the selected candidate or selected Pareto subset on held-out data. A P2 representation run can pass its embeddings to PCA, which fits on the training embeddings and projects validation and test into the same coordinate system.
5. Save `state.json`, `dataset_profile.json`, `task_specification.json`, `literature.json`, model receipts in `decisions/`, specialist artifacts and `report.md`. `result.json` links measured results to the saved plan and validation decision.

For multimodal data, a training-only dimension-reduction preview and a structured scientific task assessment precede retrieval. The primary Understanding Data visual summarizes modality dimensions, observed sparsity, pairing and detected features for PBMC, or spot-to-histology registration for spatial data. Low-dimensional structure and its association with sequencing depth are retained as supplementary QC diagnostics; depth colors are not biological classes. The router checks coverage of the user's objective and can repair omissions before analysis. Repeat `--require-task` to require specific supported tasks, as the Longleaf jobs do. The literature agent receives verified excerpts and can recommend methods outside the installed inventory. Analysis Planning maps each recommendation to the executed configuration or records why it is not used, declares a primary metric per task, and saves `analysis_plan.json` before running Multimodal Learning. If the plan fails a semantic consistency check, the planner can revise it twice using the validation errors. The accepted plan records earlier rejections and leaves unverified literature associations marked `unmapped`. Executable tasks, methods, preprocessing and metrics must still pass validation.

The Self-Improvement Loop writes `report_draft.md` and sends it to an independent critic. Up to three revisions address the current findings while carrying forward earlier feedback. The critic reviews each changed draft against the same frozen run evidence. `critique.json` records each review, revision, and stopping reason. The agent publishes the first issue-free draft, or the reviewed version with the fewest minor issues if the revision budget runs out. If none clears major review, it publishes a factual summary marked `needs_human_review`. The final deliverables are `generated_report_1.pdf` (STimage) and `generated_report_2.pdf` (PBMC), with figures embedded and editable Markdown alongside. Training, model selection and measured results stay fixed during report review.

Use `python -m project4.refresh_report --run runs/completed-run --out runs/refreshed-report` to regenerate a report. The command checks the recorded digests of the frozen analysis inputs and writes a separate output directory with review receipts. It does not repeat training or evaluation.

Use `python -m project4.report_pdf path/to/generated_report_1.md` to export an existing reviewed report without any model calls. Keep the original figure paths available when exporting.

## Cross-run policy improvement

The active `agent_policy.json` supplies versioned guidance for task interpretation, use of literature evidence, planning, validation selection and report review. Every complete analysis snapshots the policy in its run directory and records its version and SHA-256 in `state.json`. Draft and report review use that snapshot. The `policy_replay/` artifacts preserve aggregate inputs and schemas for scored decisions. They can contain the objective and study metadata, so review them before sharing.

The improvement agent reads observed task omissions, plan rejections, recommendation dispositions and critic findings from earlier runs. It proposes one new rule scoped to a single decision step and anchors the change to an observed issue. The current and candidate policy replay the same saved calls with the same model. Each decision is graded against independently labeled cases for the affected step. The grading checks cover requested tasks, executable plans, eligible citation IDs and evidence-grounded report issues, as applicable.

Promotion requires a gain on at least one holdout case, no regression on any scored case, and successful contract checks for the candidate. Ties and failed comparisons leave the active version in place. Each attempt saves its feedback, proposal, earlier and candidate results, and promotion decision. Published versions remain available for rollback, and an ongoing run keeps the version it started with.

```bash
python -m project4.policy_rsi --policy-dir runs/policy init
python -m project4.policy_rsi --policy-dir runs/policy improve \
  --runs runs/earlier-pbmc --cases configs/policy_cases/routing.json --stage task_route
python -m project4 --data data/pbmc --goal "Predict RNA and evaluate RNA-reference cell types using ATAC" \
  --out runs/next-pbmc --policy-dir runs/policy
python -m project4.policy_rsi --policy-dir runs/policy rollback 1
```

Set `PROJECT4_POLICY_DIR` to an initialized store path to use it for Longleaf jobs. To request one update after a completed local run, also pass `--rsi-cases` to the analysis command. The report is finalized before that update, and the next analysis reads the resulting active version. Use the standalone `improve` command for a collection of earlier runs, including failed runs.

`configs/policy_cases/routing.json` contains labeled examples derived from the archived PBMC and STimage objectives and a single-task control. To label another stage, point `capture` to a saved file in a run's `policy_replay/` directory. Give each case an independent ID, a `development` or `holdout` split, and an `expected` value. Task routes use `tasks` and optionally `embedding_eda`. Plan cases use `tasks`, `dataset` and optionally `require_citations`. Literature cases use `recommendations` with `task` and `kind` labels. Critic cases use `issues` with `section`, `category` and an expected `excerpt` or `issue_contains` terms. Holdout source runs are excluded from proposal feedback when their run IDs are available. Replay is a paired decision comparison on the labeled cases.

The model defaults are Luna (`gpt-5.6-luna`) for routing and search queries, Terra (`gpt-5.6-terra`) for planning and evidence extraction, and Sol (`gpt-5.6-sol`) for generative-model review and interpretation. Change them with `--fast-model`, `--planner-model`, and `--reviewer-model`. The planner sends aggregate profiles, objectives, and excerpts to the API. Use de-identified goals and local inputs approved for this workflow. For exploratory CSV input, use `--eda-label` and `--eda-row-id` to exclude metadata from the feature matrix. The previous `--p1-*` spellings remain accepted as hidden compatibility aliases.

This version reads abstracts and metadata and supports one cross-tool sequence. Dimension reduction carries out descriptive evaluation of observed geometry, while generative modeling and multimodal learning use task-specific held-out evaluations. An independent cross-tool scientific review and full paper retrieval are future work. A cell-level split estimates within-dataset performance.

## Verification

```bash
python -m unittest discover -s tests -v
```

The integration tests use synthetic data, fixture literature and recorded-in-test model decisions. They execute real P2 count-model training and P3 Ridge training, and check the plan-to-validation-to-test sequence. They require no credentials, literature service or dataset downloads.

## Longleaf submission

Log in to Longleaf and unpack this bundle in your work area. Supply the paths and account used for Project 3. The runtime must already have the published PBMC input and the bounded 12-slide DLPFC Visium subset. The script reuses the Python environment, native model checkouts and CLIP cache and submits separate jobs.

```bash
export PROJECT4_RUNTIME=/path/to/project3-runtime
export PROJECT4_ACCOUNT=your_slurm_account
read -rs -p 'OpenAI API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
bash longleaf/submit.sh --check
bash longleaf/submit.sh
```

Use `PROJECT4_PARTITION`, `PROJECT4_QOS`, and `PROJECT4_WALLTIME` to match the project allocation. An authenticated Codex CLI is an explicit alternative via `--llm-backend codex` or `PROJECT4_LLM_BACKEND=codex`. Submission prints both job IDs, writes per-job logs under `logs/`, and uses a fresh output directory per job under `runs/`.
