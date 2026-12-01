"""Evidence-only reports for the additional objective tools."""
from pathlib import Path
from reportlab.platypus import PageBreak
from .report import styles,p,table,build_pdf,recorded_agent_models


def metric_table(metrics,s):
    return table([["Measured quantity","Value"]]+[[k.replace("_"," "),f"{v:.6g}" if isinstance(v,(float,int)) else str(v)] for k,v in metrics.items()],[310,200],s)


def objective_report(run,path):
    s=styles();profile=run["profile"];plan=run.get("plan",{})
    story=[p(profile["dataset"].upper()+" | "+run["task"].replace("_"," "),s,"TitleX"),
           p("Status: "+run["status"]+" | Runtime agent: "+recorded_agent_models([run]),s,"Deck"),
           p("Objective and execution",s,"SectionX"),p(run["objective"],s),
           p(run["route"]["rationale"],s),
           table([["Data property","Recorded value"],["Modality",profile["modality"]],
             ["Train / validation / test",f"{profile['train_n']} / {profile['validation_n']} / {profile['test_n']}"],
             ["Sample shape",str(profile["sample_shape"])],["Labels available",str(profile["labels_available"])],
             ["Actual missing fractions",str(profile.get("actual_missing_fraction",{}))],
             ["Checkpoint policy","Final optimizer state at epoch/time limit"]],[170,340],s),
           p("Data-dependent plan",s,"SectionX"),p(plan.get("data_reasoning",plan.get("objective_interpretation","No model training required.")),s)]
    for c in plan.get("candidates",[]):
        story.extend([p(c["model"],s,"SectionX"),p(c["reason"],s),
                      p(c.get("hyperparameter_reasoning",""),s,"SmallX"),
                      p(f"epochs={c['epochs']}; batch={c['batch_size']}; lr={c['learning_rate']}; width={c['width']}; latent={c['latent_dim']}",s,"SmallX")])
    if run.get("trials"):
        story.extend([PageBreak(),p("Validation decisions and held-out results",s,"TitleX"),
            p("Evaluation: "+plan.get("evaluation_policy","not applicable"),s,"SectionX"),
            p(plan.get("evaluation_reason",""),s),
            p("The objective metric was declared before training. Selection uses validation only. Test results cannot revise the frozen choice. No early stopping or minimum-loss checkpoint was used.",s)])
        for trial in run["trials"]:
            story.append(p(trial["trial_id"]+" / "+trial["config"]["model"]+" / "+trial["status"],s,"SectionX"))
            if trial.get("metrics"):story.append(metric_table(trial["metrics"],s))
            if trial.get("error"):story.append(p(trial["error"],s))
            training=trial.get("training",{})
            if "epochs_recorded" in training:
                story.append(p(f"Recorded epochs {training['epochs_recorded']}; optimizer steps {training['steps']}; budget stopped {training['budget_stopped']}.",s,"SmallX"))
        if run.get("review"):
            story.append(p("Frozen selection: "+", ".join(run["review"]["selected_trials"]),s,"SectionX"))
            story.append(p(run["review"]["selection_reason"],s))
        for result in run.get("test_results",[]):
            story.extend([p("Test / "+result["trial_id"],s,"SectionX"),metric_table(result["metrics"],s)])
    story.extend([PageBreak(),p("Findings, use and limits",s,"TitleX")])
    for heading,key in [("Findings","findings"),("Recommendations","recommendations"),("Limitations","limitations")]:
        story.append(p(heading,s,"SectionX"))
        lines=run.get("interpretation",{}).get(key,[])
        if key=="limitations":lines=list(dict.fromkeys(lines+run.get("limitations",[])+run["route"].get("scope_and_limitations",[])+plan.get("limitations",[])))
        for line in lines:story.append(p(line,s))
    story.extend([p("Reproducibility and outputs",s,"SectionX"),
        p("Prompts, plans, configurations, train-only feature means, masks, split indices, validation metrics and frozen selection are saved. Final task_outputs.npz contains task-specific arrays; balancing instead saves labelled augmented training data. Missing-label and already-balanced cases produce a report without fabricated metrics.",s),
        p("Source SHA-256: "+profile["source_sha256"],s,"SmallX")])
    build_pdf(path,story)


def project_task_report(runs,path):
    s=styles()
    story=[p("Generative modelling agent | Objective tools",s,"TitleX"),
        p("Architecture and decisions",s,"SectionX"),
        p("The runtime agent interprets the objective, chooses compatible model configurations and a predeclared task-specific metric. Tools perform train-only preprocessing, fixed-budget training, validation selection and held-out test evaluation. Numerical evidence, not language-model assertions, determines measured performance.",s),
        table([["Objective","Tool and evaluation"],["Generation","Prior sampling; FID or count-statistic errors"],
            ["Imputation","Denoising VAE; hidden-entry RMSE/MAE and train-mean baseline"],
            ["Anomaly detection","VAE residual scores; validation quantile threshold; proxy AUC/AP"],
            ["Representation","VAE posterior means; real-label probe F1 or reconstruction error"],
            ["Uncertainty","Conditional predictive samples; masked coverage, width, interval score"],
            ["Class balancing","Separate class VAEs; validation macro F1 versus real-only classifier"]],[130,380],s)]
    for run in runs:
        story.extend([PageBreak(),p(run["profile"]["dataset"].upper(),s,"TitleX"),
            p(run.get("task","generation")+" | "+run.get("status","completed"),s,"Deck"),p(run["objective"],s)])
        for result in run.get("test_results",[]):story.append(metric_table(result["metrics"],s))
        for line in run.get("interpretation",{}).get("findings",[]):story.append(p(line,s))
    story.extend([PageBreak(),p("Strengths, limitations and tools",s,"TitleX"),
        p("The same input interface supports six objectives; no unsupported-objective rejection is used for these tools. Labels and ground truth are never invented. Missing required labels are returned as an actionable data requirement with a report. Train/validation/test boundaries and final-checkpoint training match the recorded generation experiments.",s),
        p("Python, PyTorch, NumPy, SciPy, scikit-learn, pytorch-fid, Matplotlib and ReportLab execute the work; an authenticated Codex CLI supplies runtime language-model decisions. Injected anomaly benchmarks are proxies. Artificial missingness may differ from real missingness. Predictive intervals are not epistemic confidence guarantees. One seed and small budgets limit conclusions. New objectives must be evaluated on real datasets before claiming general robustness.",s)])
    build_pdf(path,story)
