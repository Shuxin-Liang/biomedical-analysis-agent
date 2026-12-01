"""Evidence-backed PDF reports. Numbers come from saved metrics, not LLM text."""
from pathlib import Path
from html import escape
import json
import re
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.utils import ImageReader

INK=colors.HexColor("#15344A")
TEAL=colors.HexColor("#147D92")
LIGHT=colors.HexColor("#EEF5F6")
REFERENCES=[
    ("Heusel et al. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. NeurIPS. FID.","https://arxiv.org/abs/1706.08500"),
    ("Sun et al. (2021). scDesign2: a transparent simulator that generates high-fidelity single-cell gene expression count data with gene correlations captured. Genome Biology 22:163.","https://doi.org/10.1186/s13059-021-02367-2"),
    ("Cao et al. (2021). A benchmark study of simulation methods for single-cell RNA sequencing data. Nature Communications 12:6911.","https://doi.org/10.1038/s41467-021-27130-w"),
    ("Yang et al. (2023). MedMNIST v2. Scientific Data 10:41.","https://doi.org/10.1038/s41597-022-01721-8"),
    ("Kingma & Welling (2014). Auto-Encoding Variational Bayes.","https://arxiv.org/abs/1312.6114"),
    ("Goodfellow et al. (2014). Generative Adversarial Nets.","https://arxiv.org/abs/1406.2661"),
    ("Dinh et al. (2017). Density Estimation Using Real NVP.","https://arxiv.org/abs/1605.08803"),
    ("Ho et al. (2020). Denoising Diffusion Probabilistic Models.","https://arxiv.org/abs/2006.11239"),
    ("Nichol & Dhariwal (2021). Improved Denoising Diffusion Probabilistic Models. Cosine schedule.","https://arxiv.org/abs/2102.09672"),
]


def recorded_agent_models(runs):
    names=set()
    for run in runs:
        folder=Path(run["directory"])/"agent"
        for file in folder.glob("*_metadata.json"):
            name=json.loads(file.read_text()).get("model")
            if name: names.add(name)
        if not names:
            for file in folder.glob("*_runtime.log"):
                match=re.search(r"^model:\s*(.+)$",file.read_text(),re.MULTILINE)
                if match: names.add(match.group(1).strip())
    return ", ".join(sorted(names)) or "see saved runtime metadata"


def styles():
    s=getSampleStyleSheet()
    s.add(ParagraphStyle(name="TitleX",fontName="Helvetica-Bold",fontSize=24,leading=28,textColor=INK,spaceAfter=16))
    s.add(ParagraphStyle(name="Deck",fontName="Helvetica",fontSize=11,leading=15,textColor=TEAL,spaceAfter=15))
    s.add(ParagraphStyle(name="SectionX",fontName="Helvetica-Bold",fontSize=12,leading=16,textColor=INK,spaceBefore=12,spaceAfter=6))
    s.add(ParagraphStyle(name="BodyX",fontName="Helvetica",fontSize=10.2,leading=14,spaceAfter=7))
    s.add(ParagraphStyle(name="SmallX",fontName="Helvetica",fontSize=8.6,leading=11.5,spaceAfter=5))
    return s


def p(text,s,kind="BodyX"):
    clean=str(text).replace("–","-").replace("—","-").replace("’","'")
    return Paragraph(escape(clean).replace("\n","<br/>"),s[kind])


def header_footer(canvas,doc):
    canvas.setStrokeColor(TEAL); canvas.setLineWidth(1)
    canvas.line(42,800,553,800)
    canvas.setFont("Helvetica",8); canvas.setFillColor(INK)
    canvas.drawString(42,815,"GENERATIVE MODELLING AGENT  /  PROJECT 2")
    canvas.drawString(42,26,"Evidence from recorded runs | Reproducible, budget-limited experiments")
    canvas.drawRightString(553,26,str(doc.page))


def build_pdf(path,story):
    SimpleDocTemplate(str(path),pagesize=(595.28,841.89),leftMargin=42,rightMargin=42,topMargin=58,bottomMargin=45,
                      title=Path(path).stem,author="Generative Modelling Agent").build(story,onFirstPage=header_footer,onLaterPages=header_footer)


def table(rows,widths,s):
    cells=[[p(str(x),s,"SmallX") for x in row] for row in rows]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),LIGHT),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LINEBELOW",(0,0),(-1,0),.8,TEAL),("LINEBELOW",(0,1),(-1,-1),.3,colors.HexColor("#D9E4E8")),
        ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
    return t


def picture(path,width=510,maxheight=210):
    iw,ih=ImageReader(str(path)).getSize()
    scale=min(width/iw,maxheight/ih)
    return Image(str(path),width=iw*scale,height=ih*scale,hAlign="LEFT")


def protocol_text(modality, policy="count_statistics"):
    if modality=="image":
        return ("Distribution-level comparison with 2048-dimensional pool-3 features from the FID-specific Inception-v3 weights "
          "provided by pytorch-fid. Inputs are RGB in [0,1], bilinearly resized to 299x299 and internally scaled to [-1,1]. "
          "The usual Gaussian Frechet formula is evaluated using a symmetric PSD square root. Lower is better. "
          "Images are not paired. Sample count and preprocessing are fixed across candidates.")
    selection = ("Validation selection uses the Pareto set of these three errors." if policy == "count_statistics"
                 else f"Validation selection minimizes the predeclared primary error: {policy}.")
    return ("For each aligned gene, compute its mean, sample variance (ddof=1), and zero fraction across cells. "
        "Take log10(1 + statistic) for means and variances, then compute MSE across genes; zero-fraction MSE uses untransformed proportions. "
        "All three errors are lower-is-better and are not added across scales. Cell total-count distributions use the selected genes only. "
        "Real and synthetic cells are not paired. This is a reduced evaluation adapted from scDesign2. " + selection)


def metric_rows(results,modality):
    keys=["fid"] if modality=="image" else ["mean_mse","variance_mse","zero_fraction_mse"]
    rows=[["Trial / model"]+[k.replace("_"," ") for k in keys]+["Train sec"]]
    for r in results:
        rows.append([r["trial_id"]+"\n"+r["config"]["model"]]+[f"{r['metrics'][k]:.5g}" if r["status"]=="ok" else "FAILED" for k in keys]+[f"{r.get('training',{}).get('seconds',0):.1f}"])
    return rows


def dataset_report(run,path):
    root=Path(run["directory"]); s=styles(); story=[]
    profile,plan,review=run["profile"],run["plan"],run["review"]
    name=profile["dataset"]
    split_manifest=json.loads((root/"split_manifest.json").read_text())
    story += [p(name.upper()+" | Generated analysis",s,"TitleX"),p("Runtime Codex ("+recorded_agent_models([run])+") + measured model outputs",s,"Deck")]
    story += [p("Task and data",s,"SectionX"),p(plan["objective_interpretation"],s)]
    info=[["Property","Recorded value"],["Modality",profile["modality"]],
          ["Train / validation / test",f"{profile['train_n']} / {profile['validation_n']} / {profile['test_n']}"],
          ["Training used / available",f"{profile['train_n']} / {split_manifest['train']['original_n']}"],
          ["Sample shape",str(profile["sample_shape"])],["Split policy",profile["split_policy"]],
          ["Evaluation subset",str(profile["evaluation_subsampled"])],["Random seed",str(run["seed"])]]
    if profile["modality"]=="counts": info += [["Feature selection",profile["feature_selection"]],["Count scope",profile["library_size_scope"]]]
    story += [table(info,[150,360],s),p("Agent's initial decision",s,"SectionX"),p(plan["data_reasoning"],s),
              p(plan.get("decision_summary",""),s)]
    for c in plan["candidates"]:
        story.append(p(c["model"]+": "+c["reason"],s))
        story.append(p("Hyperparameters: "+c.get("hyperparameter_reasoning","Not recorded."),s,"SmallX"))
        if c.get("expected_strengths"):
            story.append(p("Expected strengths: "+"; ".join(c["expected_strengths"]),s,"SmallX"))
        if c.get("expected_failure_modes"):
            story.append(p("Checks after training: "+"; ".join(c["expected_failure_modes"]),s,"SmallX"))
    story += [PageBreak(),p("Pre-training rationale",s,"TitleX"),
              p("Checkpoint policy",s,"SectionX"),p("Final optimizer state at the configured epoch/time limit; validation compares completed candidates.",s)]
    story += [p("Considered alternatives",s,"SectionX")]
    for item in plan["excluded_models"]: story.append(p(item,s,"SmallX"))
    story += [PageBreak(),p("Validation and model selection",s,"TitleX"),
              p(protocol_text(profile["modality"],plan["evaluation_policy"]),s)]
    widths=[160,240,110] if profile["modality"]=="image" else [145,91,91,91,92]
    story += [table(metric_rows(run["trials"],profile["modality"]),widths,s)]
    for item in review.get("candidate_assessments",[]):
        story += [p(item["trial_id"]+" / "+item["model"]+": "+item["decision"],s,"SectionX"),
                  p(item["evidence"],s,"SmallX"),
                  p("Strengths: "+"; ".join(item["strengths"]),s,"SmallX"),
                  p("Weaknesses: "+"; ".join(item["weaknesses"]),s,"SmallX")]
    story += [p("Selected: "+", ".join(review["selected_trials"]),s,"SectionX"),p(review["selection_reason"],s),
              p(review.get("decision_comparison",""),s,"SmallX")]
    for trial in run["trials"]:
        if trial["status"]=="ok":
            c=trial["config"]
            story.append(p(f"{trial['trial_id']}: learning rate {c['learning_rate']}; batch {c['batch_size']}; width {c['width']}; latent {c['latent_dim']} (used by VAE/GAN); requested epochs {c['epochs']}; recorded epochs {trial['training']['epochs_recorded']}; budget stop {trial['training']['budget_stopped']}.",s,"SmallX"))
            fig=root/"trials"/trial["trial_id"]/"training.png"
            if fig.exists(): story.append(picture(fig,maxheight=90))
        else: story.append(p(trial["trial_id"]+": "+trial.get("error","failed"),s))
    story += [PageBreak(),p("Final held-out evaluation",s,"TitleX"),p("The test set was evaluated only after validation selection was frozen. No test-driven retuning was performed.",s)]
    for result_index,r in enumerate(run["test_results"]):
        if result_index:
            story += [PageBreak(),p("Held-out evaluation | continued",s,"TitleX")]
        story.append(p(r["trial_id"]+": "+", ".join(f"{k} = {v:.5g}" for k,v in r["metrics"].items()),s,"SectionX"))
        folder=root/"final"/r["trial_id"]
        figs=["samples.png","nearest_neighbors.png"] if profile["modality"]=="image" else ["gene_statistics.png","library_size.png"]
        for fig in figs:
            if (folder/fig).exists(): story.append(picture(folder/fig,maxheight=145))
    story += [p("Findings",s,"SectionX")]
    for line in run["interpretation"]["findings"]: story.append(p(line,s))
    story += [PageBreak(),p("Use recommendations and limits",s,"TitleX")]
    for line in run["interpretation"]["recommendations"]: story.append(p(line,s))
    story.append(p("Limitations",s,"SectionX"))
    # Planning-time uncertainty is preserved in the plan JSON; do not repeat stale
    # statements such as "no training outcomes supplied" in the final findings.
    limits=list(dict.fromkeys(run["interpretation"]["limitations"]+run["limitations"]))
    for line in limits:
        line=line.replace("No images were supplied, so", "No images were supplied to the interpretation agent, so")
        line=line.replace("No images or library-size distribution plot were supplied for assessment.",
                          "The interpretation agent received numerical evidence only; the plots in this report are for human assessment.")
        story.append(p(line,s,"SmallX"))
    story += [p("Reproducibility",s,"SectionX"),p("Full prompts, JSON decisions, split indices, gene identities, hyperparameters, seeds, training histories, evaluation protocol, and measured metrics accompany this report. Checkpoints are local and excluded from the submission ZIP.",s),
              p("Source SHA-256: "+profile["source_sha256"],s,"SmallX"),p("References",s,"SectionX")]
    for title,url in REFERENCES[:4]: story.append(p(title+" "+url,s,"SmallX"))
    build_pdf(path,story)
    write_json_report=root/"report_evidence.json"
    write_json_report.write_text(json.dumps(run,indent=2,allow_nan=False),encoding="utf-8")


def project_report(runs,path):
    s=styles(); story=[]
    story += [p("An agent for generative modelling",s,"TitleX"),p("Project 2 | System design and recorded experiments",s,"Deck"),
        p("1. Objective and architecture",s,"SectionX"),
        p("The system receives a dataset, a natural-language objective, and a bounded computation budget. It profiles training data, asks an authenticated Codex CLI agent to choose compatible models and hyperparameters, trains those models, evaluates generated samples against validation data, and asks the agent to justify a final selection. Held-out test results are exposed only after selection is frozen.",s),
        table([["Stage","Input -> output"],["Inspect","Dataset -> split manifest + train-only profile"],["Plan","Profile + objective + model registry + budget -> validated JSON plan"],
            ["Execute","Plan + train split -> checkpoints + training history"],["Validate","Generated samples + validation split -> modality-specific metrics"],
            ["Select","Metrics + admissible candidates -> Codex selection and explanation"],["Report","Frozen model + test split -> synthetic data + metrics + recommendations"]],[90,420],s),
        p("2. Agent autonomy and execution boundaries",s,"SectionX"),
        p("Codex is called at runtime through codex exec with structured JSON output. There is no rule-based replacement for a failed LLM call. Its plan selects model identifiers, learning rate, width, latent dimension, batch size, and epochs, and stores its reasons in the plan. After validation it explains the completed candidates and selection. The agent assesses objective support; deterministic validators enforce model-modality compatibility and configuration bounds. One repair of an invalid plan is allowed. Numerical results come exclusively from tools; agent prompts and responses are retained.",s),
        p("For the recorded generation experiments, the protocol is image FID or count-statistic errors. The extended system first routes the user objective to a supported tool and chooses a task-specific metric before training. Imputation uses denoising and masked RMSE/MAE; anomaly detection uses residual scores and proxy AUC/AP; representation learning uses probe F1 or reconstruction; predictive uncertainty uses coverage and interval score; class balancing tests per-class VAE augmentation against a real-only classifier. Missing required class labels produce an actionable report, not invented classes.",s)]
    story += [PageBreak(),p("Models and experimental protocol",s,"TitleX"),
        p("3. Available tools and model scope",s,"SectionX"),
        table([["Family","Implemented capability"],["VAE","Convolutional image VAE; negative-binomial and Poisson count VAEs"],["GAN","Small unconditional image GAN; non-saturating logistic loss"],["Normalizing Flow","Image RealNVP; uniform dequantization, logit Jacobian, invertible affine couplings"],["Diffusion","Image DDPM; cosine schedule, epsilon prediction, 100 reverse steps"]],[110,400],s),
        p("All image implementations support 28x28 grayscale or RGB inputs. Count models preserve gene identity and sample nonnegative integer observations. Count VAE encoders use library-normalized log1p inputs while likelihood targets remain raw counts; generated library sizes follow a lognormal fitted only on training cells. NB and Poisson are observation-model alternatives within one VAE family. The base generators are unconditional; the class-balancing tool approximates labelled generation using separate class VAEs. The other three families have image adapters only.",s),
        p("4. Training and evaluation",s,"SectionX"),
        p("Training uses each family's own objective. VAE observation NLL and KL, GAN discriminator/generator losses, Flow likelihood, and Diffusion denoising loss are recorded separately and never compared across families. Adam, gradient clipping, finite-value checks, and a per-trial wall-clock budget bound execution. Checkpoints are the final optimizer state at the configured epoch/time limit. Candidate selection uses generated-data validation FID or count-distribution metrics, never raw training losses.",s),
        p(protocol_text("image"),s),p(protocol_text("counts"),s),
        p("Selection constraints are fixed in advance: lowest validation FID for images; a nondominated set under the three count errors for PBMC. Codex explains the selected candidate(s) and tradeoffs. The small experiment does not estimate across-training-seed uncertainty or assert statistically significant rankings.",s)]
    story += [PageBreak(),p("Recorded experimental results",s,"TitleX")]
    for run in runs:
        pr=run["profile"]
        sm=json.loads((Path(run["directory"])/"split_manifest.json").read_text())
        story += [p(pr["dataset"].upper(),s,"SectionX"),p(f"Train {pr['train_n']} of {sm['train']['original_n']} available; validation {pr['validation_n']}; test {pr['test_n']}; sample shape {pr['sample_shape']}. Evaluation subsampled: {pr['evaluation_subsampled']}.",s)]
        widths=[160,240,110] if pr["modality"]=="image" else [145,91,91,91,92]
        story.append(table(metric_rows(run["trials"],pr["modality"]),widths,s))
        story.append(p("Selected: "+", ".join(run["review"]["selected_trials"])+". "+run["review"]["selection_reason"],s,"SmallX"))
        for result in run["test_results"]:
            story.append(p("Test / "+result["trial_id"]+": "+", ".join(f"{k}={v:.5g}" for k,v in result["metrics"].items()),s))
    story += [p("Interpretation",s,"SectionX"),p("These are the original recorded generation results, preserved without new training or metric changes. Additional objective tools have separate controlled integration tests, not new real-data experiments in this report. The results do not establish state-of-the-art quality, clinical validity or augmentation benefit.",s)]
    story += [PageBreak(),p("Strengths, limits, and reproducibility",s,"TitleX"),
        p("5. Strengths",s,"SectionX"),p("A single command runs both datasets and routes non-generation objectives to task-specific tools. Runtime LLM choices are inspectable and constrained to real tools. Four generative families are implemented for images, and raw-count models are explicitly separated. Train-only preprocessing, fixed split manifests, matching sample counts, and a held-out final evaluation reduce leakage and inconsistent comparisons. Invalid plans, numerical failures, and unsuccessful candidates remain visible in the logs.",s),
        p("6. Limitations",s,"SectionX"),p("These recorded experiments evaluate unconditional generation. Additional objective tools are implemented separately and require separate experimental evidence. Four-family image implementations are tested, but only shortlisted candidates are benchmarked on real datasets. PBMC candidates belong to the VAE family. Image VAE samples use a clipped Gaussian decoder; Flow dequantization uses a small numerical clamp. Low-budget models may underfit.",s),
        p("FID has finite-sample bias and uses general-image features; a lower value is not medical validation. Three marginal gene statistics and a library-size plot cannot establish preservation of gene interactions or biological function. PBMC evaluation is within a single dataset/donor context, and total counts refer only to the selected genes. One training seed does not establish ranking stability. No downstream classifier, imputation experiment, or privacy guarantee is claimed.",s),
        p("7. Reproducibility and tool disclosure",s,"SectionX"),p("Implementation: Python, PyTorch, NumPy/SciPy, scikit-learn, pytorch-fid, Matplotlib, and ReportLab. Runtime agent: authenticated Codex CLI, using "+recorded_agent_models(runs)+" as recorded in runtime metadata. README provides setup and one-command execution. Package versions, configuration, source checksums, split indices, gene identifiers, random seeds, prompts, decisions, and outputs are saved. Source code and generated outputs are submitted; learned weights need not be submitted. This report is an AI-assisted draft for the student's review.",s),
        p("References",s,"SectionX")]
    for title,url in REFERENCES: story.append(p(title+" "+url,s,"SmallX"))
    build_pdf(path,story)
