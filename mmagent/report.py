"""Plots and readers' reports generated from recorded metrics."""
import json

import numpy as np
import pandas as pd

def write_report(out, index, dataset, plan, lock, results, failures, settings, demo, *, write_pdf=True):
    name = "Paired RNA/ATAC" if dataset == "pbmc" else "Spatial image/RNA"
    rule = lock["selection_rule"]
    decision = lock["validation_decision"]
    metric = rule["metric"]
    rows = [f"# {name} analysis", "", f"User goal: {plan['task']}", "",
            f"Tasks: {', '.join(plan['tasks'])}.", ""]
    if demo:
        rows.extend(["**Synthetic offline integration test.**", ""])
    else:
        rows.extend([f"Planner: `{plan['api']['model']}`. Response: `{plan['api']['completion_id']}`.", ""])
    rows.extend(["## Data and preprocessing", "", plan["preprocessing_reason"], "",
                 "```json", json.dumps(plan["preprocessing"], indent=2), "```", "",
                 "## Executed candidates", ""])
    for item in plan["candidates"]:
        run = item["candidate"]
        rows.append(f"- **{run}**. {item['reason']} Settings: `{json.dumps(item['configuration'])}`.")
    rows.extend(["", "## Validation decision", "",
                 f"Selected **{lock['winner']}** using validation {metric} ({rule['direction']}, "
                 f"tolerance {rule['tolerance']:g}). {decision['reason']}", "",
                 f"| Candidate | Validation {metric} | Test gene Pearson | Test MSE |",
                 "| --- | ---: | ---: | ---: |"])
    for candidate, record in results["candidates"].items():
        value = record["validation_metrics"].get(metric)
        test = record.get("test_expression", {})
        rows.append(f"| {candidate} | {value if value is not None else 'Unavailable'} | "
                    f"{test.get('gene_pearson', 'Not requested')} | {test.get('mse', 'Not requested')} |")
    rows.extend(["", "## Downstream results", "", "```json",
                 json.dumps(results["downstream_summary"], ensure_ascii=False, indent=2), "```", ""])
    (out / f"generated_report_{index}.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    if not demo and write_pdf:
        from .llm_report import generate_pdf

        generate_pdf(out, dataset, settings)


def training_plot(path, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = pd.DataFrame(history)
    x = "epoch"
    keys = [k for k in ("train_loss", "validation_gene_pearson", "validation_native_loss") if k in records]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(4*len(keys), 3), squeeze=False, layout="constrained")
    for ax, key in zip(axes[0], keys):
        groups = records.groupby("stage") if "stage" in records else [("", records)]
        for label, group in groups:
            ax.plot(group[x], group[key], label=label)
        if "stage" in records:
            ax.legend(fontsize=7)
        ax.set(xlabel="Epoch", ylabel=key.replace("_", " "))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def marker_plot(path, evidence):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = pd.DataFrame({k: v.get("scores", {}) for k, v in evidence.items()}).T
    if scores.empty:
        return
    fig, ax = plt.subplots(figsize=(7, max(3, .32*len(scores))), layout="constrained")
    matrix = ax.imshow(scores, aspect="auto", cmap="coolwarm")
    ax.set_xticks(range(len(scores.columns)), scores.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(scores)), scores.index)
    ax.set(ylabel="Training RNA cluster", title="Marker scores")
    fig.colorbar(matrix, ax=ax)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def confusion_plot(path, report):
    if "confusion" not in report:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(report["support"])
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    fig.colorbar(ax.imshow(report["confusion"], cmap="Blues"), ax=ax)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted", ylabel="RNA reference")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def spatial_plot(path, obs, truth, clusters, genes, y, pred):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1 + len(genes), 2, squeeze=False, figsize=(8, 4 * (1 + len(genes))), layout="constrained")
    for ax, z, name in zip(axes[0], [truth, clusters], ["Reference regions", "Joint clusters"]):
        codes, values = pd.factorize(z, sort=True)
        for i, value in enumerate(values):
            m = codes == i
            ax.scatter(obs.x_coord[m], obs.y_coord[m], s=3, label=str(value))
        ax.legend(markerscale=2, fontsize=6)
        ax.set_title(name)
    for i, (index, gene) in enumerate(genes, 1):
        lo, hi = np.min(y[:, index]), np.max(y[:, index])
        for ax, v, tag in zip(axes[i], [y, pred], ["observed", "predicted"]):
            field = ax.scatter(obs.x_coord, obs.y_coord, c=v[:, index], s=3, vmin=lo, vmax=hi)
            ax.set_title(f"{gene} {tag}")
            fig.colorbar(field, ax=ax)
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def embedding_plot(path, train, test, train_labels, test_labels, ids, title, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from umap import UMAP

    projector = UMAP(n_neighbors=min(15, len(train)-1), random_state=seed, n_jobs=1).fit(train)
    z = np.concatenate([projector.embedding_, projector.transform(test)])
    labels = np.concatenate([train_labels, test_labels])
    pd.DataFrame({"sample_id": ids, "x": z[:, 0], "y": z[:, 1],
                  "reference_type": labels}).to_csv(path.with_suffix(".csv"), index=False)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    for label in sorted(set(labels)):
        idx = labels == label
        ax.scatter(z[idx, 0], z[idx, 1], s=3, label=label, alpha=.55)
    ax.legend(markerscale=3, fontsize=7)
    ax.set(title=title, xlabel="UMAP 1", ylabel="UMAP 2")
    fig.savefig(path, dpi=140)
    plt.close(fig)
