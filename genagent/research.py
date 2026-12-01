"""Read-only analysis of completed runs; all new evidence lives in a fresh directory."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from .agent import CodexAgent,TEXT,TEXTS,obj,write_json,validate_plan
from .models import CAPABILITIES
from .literature import research_literature
from .benchmarks import plan_baselines,execute_benchmarks

PROFILE_KEYS=("dataset","modality","train_n","validation_n","sample_shape","min","max","missing_fraction",
              "class_counts","labels_available","zero_fraction","genes","feature_selection","mean_library_size",
              "library_size_scope","median_variance_to_mean","preprocessing_notes")
STEP=obj({"action":{"type":"string","enum":["keep_current","repeat_seed","adjust_hyperparameters","add_evaluation","collect_labels"]},
          "reason":TEXT,"evidence_refs":TEXTS})
PROPOSAL=obj({"model":{"type":"string","enum":list(CAPABILITIES)},"epochs":{"type":"integer"},
              "batch_size":{"type":"integer"},"learning_rate":{"type":"number"},"latent_dim":{"type":"integer"},
              "width":{"type":"integer"},"reason":TEXT})
CRITIQUE_SCHEMA=obj({"findings":{"type":"array","items":obj({"claim":TEXT,"evidence_refs":TEXTS})},
    "recommendations":TEXTS,"limitations":TEXTS,"next_steps":{"type":"array","items":STEP},
    "proposed_candidates":{"type":"array","items":PROPOSAL},"execute":{"type":"boolean","enum":[False]}})


def snapshot(root):
    root=Path(root)
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def protect_paths(source,out):
    source=Path(source).resolve();out=Path(out).resolve()
    protected=source
    if (source/"run_summary.json").exists() and ((source.parent/"report.pdf").exists() or (source.parent/"generated_report_1.pdf").exists()):
        protected=source.parent
    if out==protected or protected in out.parents or out in protected.parents:
        raise ValueError("Research output must be outside and separate from the recorded experiment tree")
    if out.exists():raise FileExistsError("Research output already exists; use a fresh directory")
    return protected,out


def validation_view(run):
    """Whitelist evidence, rather than deleting a few known test-result keys."""
    profile={k:run["profile"][k] for k in PROFILE_KEYS if k in run["profile"]}
    if "actual_missing_fraction" in run["profile"]:
        profile["actual_missing_fraction"]={k:v for k,v in run["profile"]["actual_missing_fraction"].items() if k in ("train","val")}
    trials=[]
    for r in run.get("trials",[]):
        trials.append({k:r[k] for k in ("trial_id","status","config","metrics","training","error") if k in r})
    plan=run.get("plan",{})
    return {"task":run.get("task","generation"),"objective":run["objective"],"profile":profile,
        "validation_results":trials,"predeclared_policy":plan.get("evaluation_policy"),
        "frozen_selection":{"selected_trials":run.get("review",{}).get("selected_trials",[])}}


def load_validation_data(source,run,args,out):
    from .objectives import load_objective_data
    source=Path(source);config=json.loads((source/"task_config.json").read_text())
    name=run["profile"]["dataset"]
    source_file=args.source or config.get("source")
    if source_file and not Path(source_file).is_file():raise FileNotFoundError("Raw source file unavailable; provide --source")
    if not source_file and name=="custom":raise FileNotFoundError("Custom data need --source")
    if not source_file and not args.allow_download:
        file="pathmnist.npz" if name=="pathmnist" else "pbmc3k.tar.gz"
        if not (Path(args.cache)/file).is_file():raise FileNotFoundError("Dataset cache missing; provide --cache or explicitly allow downloads")
    if Path(args.cache).resolve()==source.resolve() or source.resolve() in Path(args.cache).resolve().parents:
        raise ValueError("Data cache must not be inside the recorded dataset directory")
    values=dict(config);values.update(cache=str(Path(args.cache).resolve()),source=source_file)
    for key,default in [("seed",42),("train_cap",4096),("eval_cap",0),("genes",512)]:values.setdefault(key,default)
    directory=Path(out)/"data_preparation";directory.mkdir(parents=True,exist_ok=True)
    data,labels,genes,profile,splits,missing=load_objective_data(name,SimpleNamespace(**values),directory)
    if profile["source_sha256"]!=run["profile"]["source_sha256"]:raise ValueError("Raw source checksum differs from the recorded experiment")
    original=json.loads((source/"split_manifest.json").read_text())
    if splits!=original:raise ValueError("Data splits/gene selection differ; an aligned benchmark cannot be claimed")
    # The shared reader loads a split archive; only these arrays cross the tool boundary.
    return ({s:data[s] for s in ("train","val")},{s:labels[s] for s in ("train","val") if s in labels},
            {s:missing[s] for s in ("train","val")},genes)


def compare_validation(view,benchmarks):
    comparisons=[]
    policy=view["predeclared_policy"]
    keys=("mean_mse","variance_mse","zero_fraction_mse") if policy=="count_statistics" else (("fid",) if policy=="image_fid" else (policy,))
    maximizing=policy in ("proxy_roc_auc","proxy_average_precision","probe_macro_f1","augmented_macro_f1")
    for baseline in benchmarks.get("results",[]):
        if baseline["status"]!="ok":continue
        for trial in view["validation_results"]:
            if trial.get("status")!="ok":continue
            shared=[k for k in keys if k and k in baseline["metrics"] and k in trial["metrics"]]
            item={"baseline_id":baseline["baseline_id"],"trial_id":trial["trial_id"],"per_metric":{}}
            for key in shared:
                b,t=baseline["metrics"][key],trial["metrics"][key]
                item["per_metric"][key]={"baseline":b,"model":t,"model_better":bool(t>b if maximizing else t<b),"equal":bool(t==b)}
            if not shared:item["note"]="No shared predeclared metric; do not infer a winner from different diagnostics."
            comparisons.append(item)
    return comparisons


def evidence_index(view,literature,benchmarks):
    refs={}
    for r in view["validation_results"]:
        for key,value in r.get("metrics",{}).items():refs[f"validation:{r['trial_id']}:{key}"]=value
        if r.get("status")=="failed":refs[f"validation:{r['trial_id']}:failure"]=r.get("error","failed")
    for r in benchmarks.get("results",[]):
        if r["status"]!="ok":refs[f"baseline:{r['baseline_id']}:status"]=r.get("error",r["status"])
        for key,value in r.get("metrics",{}).items():refs[f"baseline:{r['baseline_id']}:{key}"]=value
    for note in literature["reading"]["notes"]:refs[note["paper_id"]]=note["supported_claim"] or "Metadata-only record; no method claim supported"
    refs["literature:status"]=literature["retrieval_status"]
    refs["benchmark:status"]=benchmarks["status"]
    refs["protocol:checkpoint"]="Final optimizer state under fixed epoch/time budget"
    return refs


def validate_critique(value,view,refs,max_proposals,max_epochs):
    if value["execute"] is not False:raise ValueError("Research proposals must never execute training")
    for row in value["findings"]+value["next_steps"]:
        if not row["evidence_refs"] or not set(row["evidence_refs"]).issubset(refs):raise ValueError("Every finding/step needs known evidence references")
    proposals=value["proposed_candidates"]
    if len(proposals)>max_proposals:raise ValueError("Too many proposed trials")
    if proposals:
        policy="image_fid" if view["profile"]["modality"]=="image" else "count_statistics"
        validate_plan({"proceed":True,"evaluation_policy":policy,"candidates":proposals},view["profile"]["modality"],max_proposals,max_epochs)
        if view["task"]!="generation" and any(c["model"] not in ("image_vae","count_nb_vae","count_poisson_vae") for c in proposals):
            raise ValueError("Encoder-based tasks require VAE proposals")
    return value


def reflect(agent,view,literature,benchmarks,comparisons,max_proposals,max_epochs):
    refs=evidence_index(view,literature,benchmarks)
    evidence={"run":view,"literature":literature,"benchmarks":benchmarks,"comparisons":comparisons,"evidence_index":refs,
              "proposal_budget":{"max_trials":max_proposals,"max_epochs":max_epochs}}
    for attempt in range(2):
        value=agent.call(f"research_critique_{attempt+1}","Critique the measured validation evidence and useful simple baselines. "
            "Every finding and next step must cite evidence_index keys. Distinguish measured results, literature suggestions and hypotheses. "
            "If evidence is weak prefer repeat_seed, add_evaluation, or keep_current. Do not claim utility, true anomaly detection or "
            "calibration from unsupported evidence. Never choose using held-out final metrics; none are supplied. Existing selection and "
            "training protocol remain frozen. execute must be false. Propose at most max_trials configurations, epochs 1..max_epochs, "
            "batch_size [16,32,64,128], learning_rate 1e-5..0.003, latent_dim [8,16,32,64], width [16,32,64,128,256]. "
            "Models must match modality; non-generation tasks require VAEs. Training proposals are not executed by this tool.",evidence,CRITIQUE_SCHEMA)
        try:return validate_critique(value,view,refs,max_proposals,max_epochs)
        except (KeyError,ValueError) as exc:
            if attempt:raise
            evidence.update(previous_invalid_critique=value,validation_error=str(exc))


def write_research_report(out,view,literature,plan,benchmarks,comparisons,critique):
    lines=["# Independent research analysis","",f"Task: {view['task']}",f"Objective: {view['objective']}","",
        "Original training, model selection, final metrics, generated arrays and reports are unchanged. This analysis uses validation evidence only. No additional generative-model training was executed; selected baseline tools may fit simple models to training data.","",
        "## Literature",literature["reading"]["synthesis"],"",
        "## Baseline decisions",plan["decision_reason"],""]
    for spec in plan["selected"]:lines.append(f"- {spec['baseline_id']}: {spec['reason']}")
    lines.extend(["","## Baseline validation evidence",f"Execution status: {benchmarks['status']}",""])
    for result in benchmarks.get("results",[]):
        lines.append(f"- {result['baseline_id']}: {result['status']}; metrics={json.dumps(result.get('metrics',{}))}")
    if comparisons:
        lines.extend(["","Comparisons use only shared predeclared metrics. Unlike scales are not combined.","```json",json.dumps(comparisons,indent=2),"```"])
    lines.extend(["","## Findings"])
    for row in critique["findings"]:lines.append(row["claim"]+" ["+", ".join(row["evidence_refs"])+"]")
    lines.extend(["","## Recommendations"]+critique["recommendations"]+["","## Limits"]+critique["limitations"])
    lines.extend(["","## Next steps — proposals only"])
    for row in critique["next_steps"]:lines.append(row["action"]+": "+row["reason"])
    (Path(out)/"research_report.md").write_text("\n\n".join(lines))


def analyze_run(source,out,args,agent_factory=CodexAgent):
    source=Path(source).resolve();protected,out=protect_paths(source,out)
    if not (source/"run_summary.json").is_file():raise FileNotFoundError("--run-dir must identify one dataset run containing run_summary.json")
    cache=Path(args.cache).resolve()
    if cache==protected or protected in cache.parents:raise ValueError("Raw-data cache must be outside the protected experiment tree")
    paper_cache=Path(getattr(args,"paper_cache",None) or out/"paper_cache").resolve()
    if paper_cache==protected or protected in paper_cache.parents:raise ValueError("Paper cache must be outside recorded experiments")
    before=snapshot(protected);out.mkdir(parents=True)
    run=json.loads((source/"run_summary.json").read_text());view=validation_view(run)
    write_json(out/"input_validation_evidence.json",view)
    write_json(out/"analysis_config.json",{k:v for k,v in vars(args).items() if isinstance(v,(str,int,float,bool,type(None)))})
    status="failed"
    try:
        agent=agent_factory(out/"agent",args.codex)
        literature=research_literature(agent,view["profile"],view["objective"],out,args.offline,args.papers_file,args.search_timeout,paper_cache)
        plan=plan_baselines(agent,view["profile"],view["objective"],view["task"],literature,args.max_baselines)
        write_json(out/"baseline_plan.json",plan)
        benchmarks={"status":"planned_only","results":[],"selection_unchanged":True}
        if args.benchmark and plan["selected"]:
            try:
                data,labels,missing,genes=load_validation_data(source,run,args,out)
                image_evaluator=None
                if args.image_fid:
                    from .evaluate import FIDEvaluator
                    image_evaluator=FIDEvaluator(out/"fid_cache",args.device,args.fid_batch)
                settings={"mask_rate":.2,"interval_level":.9,"anomaly_quantile":.95,"max_synthetic":4096}
                settings.update(run.get("settings",{}))
                benchmarks=execute_benchmarks(plan,view["task"],data,labels,missing,settings,run["seed"],out/"benchmarks",args.benchmark_seconds,image_evaluator)
                write_json(out/"alignment.json",{"source_checksum_and_split_manifest_match":True,"observations_used":["train","val"]})
            except Exception as exc:
                benchmarks={"status":"unavailable","results":[],"error":str(exc),"selection_unchanged":True}
        write_json(out/"benchmark_results.json",benchmarks)
        comparisons=compare_validation(view,benchmarks);write_json(out/"validation_comparisons.json",comparisons)
        critique=reflect(agent,view,literature,benchmarks,comparisons,args.max_proposals,args.max_epochs)
        write_json(out/"critique.json",critique)
        write_json(out/"next_experiment.json",{"execute":False,"steps":critique["next_steps"],"proposed_candidates":critique["proposed_candidates"],
                                              "original_selection_unchanged":True,"training_protocol":"final optimizer state; fixed epoch/time budget"})
        write_research_report(out,view,literature,plan,benchmarks,comparisons,critique)
        status="completed"
        return {"status":status,"out":str(out),"benchmark_status":benchmarks["status"]}
    finally:
        after=snapshot(protected);unchanged=before==after
        write_json(out/"preservation.json",{"protected_root":str(protected),"unchanged":unchanged,"files_checked":len(before),
            "before_sha256":before,"after_sha256":after})
        write_json(out/"status.json",{"status":status,"recorded_files_unchanged":unchanged})
        if not unchanged:raise RuntimeError("Recorded experiment files changed during independent analysis")


def main():
    parser=argparse.ArgumentParser(description="Research a completed dataset run without changing its results")
    parser.add_argument("--run-dir",required=True,help="Dataset directory, e.g. results/pbmc3k")
    parser.add_argument("--out",required=True,help="Fresh independent research directory")
    parser.add_argument("--cache",default="work/cache",help="Raw dataset cache, never the recorded result directory")
    parser.add_argument("--source",help="Optional raw source override, verified against recorded checksum")
    parser.add_argument("--allow-download",action="store_true")
    parser.add_argument("--offline",action="store_true",help="No scholarly HTTP requests; requires a cache or --papers-file")
    parser.add_argument("--paper-cache",default="work/paper_cache",help="Reusable metadata cache outside recorded results")
    parser.add_argument("--papers-file",help="Explicitly supplied local metadata, not labelled live retrieval")
    parser.add_argument("--benchmark",action="store_true",help="Execute selected simple baselines on aligned validation data")
    parser.add_argument("--image-fid",action="store_true",help="Optional costly FID for image baselines; may download weights")
    parser.add_argument("--device",choices=["cpu","cuda","mps"],default="cpu")
    parser.add_argument("--fid-batch",type=int,default=16)
    parser.add_argument("--benchmark-seconds",type=float,default=120)
    parser.add_argument("--search-timeout",type=int,default=8)
    parser.add_argument("--max-baselines",type=int,default=3)
    parser.add_argument("--max-proposals",type=int,default=2)
    parser.add_argument("--max-epochs",type=int,default=20)
    parser.add_argument("--codex",default="codex")
    args=parser.parse_args()
    if not 1<=args.max_baselines<=3 or not 1<=args.max_proposals<=2 or args.max_epochs<1:parser.error("Invalid bounded plan budget")
    if args.benchmark_seconds<=0 or not 1<=args.search_timeout<=20 or args.fid_batch<1:parser.error("Invalid execution budget")
    print(json.dumps(analyze_run(args.run_dir,args.out,args),indent=2))


if __name__=="__main__":main()
