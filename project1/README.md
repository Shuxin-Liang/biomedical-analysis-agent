# Project 1 · Adaptive dimensionality reduction and EDA

Give the agent a dataset. It profiles the input, prepares the feature matrix, selects a small set of feasible two-dimensional methods, chooses their settings and compares their geometric fidelity. The standalone workflow uses reproducible, data-dependent rules and runs offline. In Project 4, the same executor accepts a literature-aware plan from the shared planner.

## Quick start

Run these commands from the directory containing `project1/`. Use Python 3.12.

```bash
python -m pip install -r project1/requirements.txt
python -m project1 --demo --out runs/project1-demo
python -m project1 --data measurements.csv --row-id sample_id --label group --out runs/measurements
```

The demo uses the Wisconsin Diagnostic Breast Cancer and Optical Recognition of Handwritten Digits datasets shipped with scikit-learn. It saves `generated_report_1.md` and `generated_report_2.md` in their respective dataset directories. The labels color the plots and are excluded from preprocessing, planning, and scoring.

## Inputs and options

- **CSV** with a header. Use `--label` and `--row-id` to exclude metadata. The reader infers numeric and categorical columns. It imputes partially missing numeric columns with medians and one-hot encodes eligible categories. It removes constant, all-missing, and high-cardinality fields.
- **Dense NPZ** with a two-dimensional numeric `matrix`. Optional keys include `feature_names`, `labels`, and `row_ids`. Use numeric or Unicode arrays.
- **SciPy sparse NPZ** saved by `scipy.sparse.save_npz`. Sparse data stay sparse through preprocessing and use TruncatedSVD as the linear baseline. Use `--counts` to apply per-row library-size normalization and `log1p` to raw nonnegative integer data before feature scaling.
- Use `--geometry local` to prioritize neighborhoods or `--geometry global` to prioritize pairwise distance ranking. The default `auto` weights the two equally. `--max-methods` defaults to three, and `--max-samples` defaults to 2,000. Rows are sampled once with the supplied seed when the limit is exceeded. Use `--methods` to explicitly request a bounded comparison.

## Planning and evaluation

The plan considers row count, dimensionality, sparse storage and a bounded estimate of two-component variance retention. It sizes neighborhoods and t-SNE perplexity from the number of rows. The method catalog includes PCA, Incremental PCA, TruncatedSVD, metric MDS, Isomap, LLE, Laplacian Eigenmaps, Diffusion Maps, GPLVM, t-SNE, and UMAP. Exact algorithms have tighter sample budgets. UMAP is available when installed. GPLVM optimizes two latent coordinates per row under a fixed RBF kernel and Gaussian observation noise, with convergence reported in the diagnostics.

Candidates use the same seeded sample of up to 400 rows for evaluation. The reference is the preprocessed input geometry. The local score averages trustworthiness, continuity and neighbor overlap. The global score maps pairwise-distance Spearman correlation onto a zero-to-one scale. The requested geometry sets the ranking weights. The ranking describes the observed sample. It provides no estimate of classification accuracy, clinical validity or out-of-sample performance. Reports retain candidate failures and numerical warnings.

Each run contains `dataset_profile.json`, `preprocessing.json`, `plan.json`, `metrics.json`, a generated report, and coordinates and scatterplots for successful candidates. The seed and source row indices make the comparison auditable. Project 4 uses the same execution path through `python -m project4 --data ... --goal ... --out ...`.

Run `python -m unittest -v project1.test_project1` to check input preparation, scoring and every installed method on a small synthetic manifold.
