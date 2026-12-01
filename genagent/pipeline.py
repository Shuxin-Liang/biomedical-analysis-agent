import argparse
import importlib.metadata
import json
import os
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .agent import CodexAgent,make_plan,review,write_json,validate_plan,INTERPRET_SCHEMA
from .data import load_data
from .train import train_candidate,generate,restore
from .evaluate import FIDEvaluator,fid_from_features,count_metrics,count_plots,image_plots,training_plot
from .report import dataset_report,project_report,protocol_text


def save_samples(path,x,modality,genes):
    if modality=="image":
        np.savez_compressed(path,images=np.rint(x.transpose(0,2,3,1)*255).astype(np.uint8))
    else:
        np.savez_compressed(path,counts=x.astype(np.int32),gene_names=genes)


def run_generation(name,args,*, decision_client=None, prepared=None):
    directory=Path(args.out).resolve()/name
    directory.mkdir(parents=True,exist_ok=True)
    config={k:v for k,v in vars(args).items() if k not in ("resume","out","cache")}
    config["dataset"]=name
    manifest=directory/"task_config.json"
    if manifest.exists():
        if not args.resume: raise FileExistsError(f"Existing run: {directory}. Use a new --out or --resume.")
        saved_config=json.loads(manifest.read_text())
        defaults={"task":"auto","mask_rate":.2,"mc_samples":32,"interval_level":.9,"anomaly_quantile":.95,"max_synthetic":4096}
        compared={**defaults,**saved_config}
        if compared!=config: raise ValueError("Resume configuration differs from the saved run.")
    else: write_json(manifest,config)
    data,labels,genes,profile,splits=(prepared[:5] if prepared is not None else
        load_data(name,args.cache,args.seed,args.train_cap,args.eval_cap,args.genes,args.source))
    old=directory/"dataset_profile.json"
    if args.resume and old.exists() and json.loads(old.read_text())!=profile:
        raise ValueError("Dataset/profile changed since original run.")
    write_json(old,profile); write_json(directory/"split_manifest.json",splits)
    if genes is not None: (directory/"gene_names.txt").write_text("\n".join(genes)+"\n")
    objective=args.objective or ("Generate new tissue images resembling this dataset for exploratory inspection." if profile["modality"]=="image" else "Generate synthetic raw-count cells preserving expression statistics for exploratory analysis.")
    agent=decision_client if decision_client is not None else CodexAgent(directory/"agent",args.codex)
    budget=dict(max_trials=args.max_trials,max_epochs=args.max_epochs,training_seconds_per_trial=args.train_seconds,
                checkpoint_policy="last optimizer state; fixed epoch/time budget",device=args.device)
    plan_path=directory/"experiment_plan.json"
    adaptive = decision_client is not None
    plan=json.loads(plan_path.read_text()) if args.resume and plan_path.exists() else make_plan(
        agent,profile,objective,budget,adaptive_count_metrics=adaptive)
    validate_plan(plan,profile["modality"],args.max_trials,args.max_epochs,adaptive_count_metrics=adaptive)
    write_json(plan_path,plan)
    write_json(directory/"evaluation_protocol.json",{"description":protocol_text(profile["modality"],plan["evaluation_policy"]),
        "evaluation_policy":plan["evaluation_policy"],
        "validation_n":len(data["val"]),"synthetic_validation_n":len(data["val"]),"seed":args.seed,
        "paired_samples":False,"test_used_for_selection":False,
        "within_model_checkpoint_rule":"last optimizer step; fixed epoch/time budget; matches supplied reports"})
    if profile["modality"]=="image":
        evaluator=FIDEvaluator(args.cache,args.device,args.fid_batch)
        real_val=evaluator.features(data["val"],directory/"validation_features.npy")
    else: evaluator=None
    trials=[]
    for i,cfg in enumerate(plan["candidates"]):
        trial_id=f"trial_{i+1:02d}"
        trial_dir=directory/"trials"/trial_id
        record_file=trial_dir/"result.json"
        if args.resume and record_file.exists():
            record=json.loads(record_file.read_text())
            if record["config"]!=cfg: raise ValueError("Trial configuration changed.")
            trials.append(record); continue
        trial_dir.mkdir(parents=True,exist_ok=True)
        print(f"{name}: training {trial_id} {cfg['model']}",flush=True)
        record={"trial_id":trial_id,"config":cfg}
        try:
            model,summary=train_candidate(data["train"],data["val"],cfg,trial_dir,args.seed+i,args.device,
                                          args.train_seconds)
            # Same sampling seed across candidates; generation independent of validation observations.
            synthetic=generate(model,len(data["val"]),args.device,args.seed+1000,batch_size=cfg["batch_size"])
            if profile["modality"]=="image":
                # Evaluate exactly the quantized images that are saved for reproducibility.
                synthetic=np.rint(synthetic*255).astype(np.float32)/255
                fake_features=evaluator.features(synthetic,trial_dir/"synthetic_features.npy")
                metrics={"fid":fid_from_features(real_val,fake_features)}
                neighbors=image_plots(data["val"],synthetic,data["train"],trial_dir,args.cache)
                write_json(trial_dir/"nearest_neighbors.json",neighbors)
            else:
                metrics=count_metrics(data["val"],synthetic)
                count_plots(data["val"],synthetic,trial_dir,args.cache)
            save_samples(trial_dir/"synthetic_validation.npz",synthetic,profile["modality"],genes)
            history=json.loads((trial_dir/"training_history.json").read_text())
            training_plot(history,trial_dir/"training.png",args.cache)
            record.update(status="ok",training=summary,metrics=metrics)
            del model
        except Exception as exc:
            record.update(status="failed",error=str(exc),metrics={})
            (trial_dir/"error.txt").write_text(traceback.format_exc())
            print(f"FAILED: {exc}",flush=True)
        write_json(record_file,record); trials.append(record)
        write_json(directory/"validation_results.json",trials)
    selection_path=directory/"selection.json"
    selection=json.loads(selection_path.read_text()) if args.resume and selection_path.exists() else review(agent,profile,plan,trials)
    write_json(selection_path,selection)
    if not selection["selected_trials"]:
        raise RuntimeError("All candidates failed; inspect validation_results.json. No fabricated final result.")
    if evaluator: real_test=evaluator.features(data["test"],directory/"test_features.npy")
    tests=[]
    for trial_id in selection["selected_trials"]:
        final_dir=directory/"final"/trial_id; final_dir.mkdir(parents=True,exist_ok=True)
        result_path=final_dir/"result.json"
        if args.resume and result_path.exists(): tests.append(json.loads(result_path.read_text())); continue
        model=restore(directory/"trials"/trial_id/"checkpoint.pt",data["train"],args.device)
        synthetic=generate(model,len(data["test"]),args.device,args.seed+2000)
        if evaluator:
            synthetic=np.rint(synthetic*255).astype(np.float32)/255
            metrics={"fid":fid_from_features(real_test,evaluator.features(synthetic,final_dir/"features.npy"))}
            write_json(final_dir/"nearest_neighbors.json",image_plots(data["test"],synthetic,data["train"],final_dir,args.cache))
        else:
            metrics=count_metrics(data["test"],synthetic)
            count_plots(data["test"],synthetic,final_dir,args.cache)
        save_samples(final_dir/"synthetic_data.npz",synthetic,profile["modality"],genes)
        result={"trial_id":trial_id,"metrics":metrics,"synthetic_n":len(synthetic),"reference_n":len(data["test"]),"sampling_seed":args.seed+2000}
        write_json(result_path,result); tests.append(result)
        del model
    interpretation_path=directory/"interpretation.json"
    if args.resume and interpretation_path.exists(): interpretation=json.loads(interpretation_path.read_text())
    else:
        interpretation=agent.call("interpretation","Write 2-3 concise findings, 2-3 recommendations, and 3-5 limitations. "
            "Use only the supplied measured evidence. Do not claim visual appearance unless shown images (none are supplied here). "
            "No downstream experiment or gene-correlation evaluation was performed. No clinical or privacy claim. "
            "A finite FID or small marginal error alone does not prove useful data. Compare test to validation cautiously. "
            "Explain what the evidence supports and what it does not. The checkpoint is the final optimizer state under the fixed budget; "
            "cross-model selection uses generated-data validation metrics. "
            "Do not propose changing the frozen selection based on test metrics.",
            {"profile":profile,"objective":objective,"plan":plan,"validation":trials,"selection":selection,"test":tests},INTERPRET_SCHEMA)
        write_json(interpretation_path,interpretation)
    limits=["One training seed per candidate; no confidence interval for differences between trained models.",
            "This recorded run evaluates unconditional generation only. Other task tools are separate; no downstream utility or privacy experiment was performed in this run."]
    if evaluator: limits += ["FID depends on feature extractor and finite sample size; it does not establish clinical validity.","Nearest-neighbor display is a qualitative diagnostic, not a privacy guarantee."]
    else: limits += ["Marginal statistics do not measure gene interactions or establish biological function.","Library sizes refer only to the selected gene set. Cell split does not establish donor-level generalization."]
    run={"directory":str(directory),"objective":objective,"seed":args.seed,"profile":profile,"plan":plan,"trials":trials,
         "review":selection,"test_results":tests,"interpretation":interpretation,"limitations":limits}
    report_name="generated_report_1.pdf" if name=="pathmnist" else "generated_report_2.pdf" if name=="pbmc3k" else "generated_report.pdf"
    dataset_report(run,Path(args.out)/report_name)
    write_json(directory/"run_summary.json",run)
    print(f"Completed {name}: {Path(args.out)/report_name}",flush=True)
    return run


def run_dataset(name,args):
    if args.task=="generation" or (args.task=="auto" and not args.objective):
        return run_generation(name,args)
    from .objectives import run_objective_dataset
    return run_objective_dataset(name,args)


def main():
    parser=argparse.ArgumentParser(description="Run the complete data -> runtime Codex -> train -> validate -> test -> report pipeline.")
    parser.add_argument("--dataset",choices=["both","pathmnist","pbmc3k","custom"],default="both")
    parser.add_argument("--source",help="Custom NPZ or replacement source file")
    parser.add_argument("--objective",help="Natural language objective. Default: unconditional exploratory sample generation.")
    parser.add_argument("--cache",default="work/cache")
    parser.add_argument("--out",default="results")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--train-cap",type=int,default=4096,help="0 uses all training samples")
    parser.add_argument("--eval-cap",type=int,default=0,help="0 uses complete validation/test splits; positive values are explicitly recorded subsamples")
    parser.add_argument("--genes",type=int,default=512,help="Train-selected gene count; 0 means all eligible genes")
    parser.add_argument("--max-trials",type=int,default=2)
    parser.add_argument("--max-epochs",type=int,default=20)
    parser.add_argument("--train-seconds",type=int,default=180)
    from .objectives import TASKS
    parser.add_argument("--task",choices=["auto"]+list(TASKS),default="auto",
                        help="auto lets the runtime agent interpret --objective")
    parser.add_argument("--mask-rate",type=float,default=.2)
    parser.add_argument("--mc-samples",type=int,default=32)
    parser.add_argument("--interval-level",type=float,default=.9)
    parser.add_argument("--anomaly-quantile",type=float,default=.95)
    parser.add_argument("--max-synthetic",type=int,default=4096)
    parser.add_argument("--device",choices=["cpu","cuda","mps"],default="cpu")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--fid-batch",type=int,default=16)
    parser.add_argument("--codex",default="codex")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.dataset=="both" and args.source: parser.error("--source requires one dataset")
    if min(args.max_trials,args.max_epochs,args.train_seconds,args.threads,args.fid_batch,
           args.mc_samples,args.max_synthetic)<1: parser.error("Budgets, MC samples, and batch sizes must be positive")
    if min(args.train_cap,args.eval_cap,args.genes)<0: parser.error("Caps and min-delta must be nonnegative")
    if not 0<args.mask_rate<1: parser.error("--mask-rate must be between 0 and 1")
    if not 0<args.interval_level<1 or not 0<args.anomaly_quantile<1: parser.error("Probability levels must be between 0 and 1")
    if args.mc_samples<8: parser.error("--mc-samples must be at least 8")
    if args.device=="cuda" and not torch.cuda.is_available(): parser.error("--device cuda requested but CUDA is unavailable")
    torch.set_num_threads(args.threads)
    os.environ.setdefault("MPLCONFIGDIR",str(Path(args.cache).resolve()/"matplotlib"))
    Path(args.out).mkdir(parents=True,exist_ok=True)
    packages={k:importlib.metadata.version(k) for k in ["torch","torchvision","numpy","scipy","matplotlib","pytorch-fid","reportlab"]}
    write_json(Path(args.out)/"environment.json",packages)
    names=["pathmnist","pbmc3k"] if args.dataset=="both" else [args.dataset]
    runs=[run_dataset(name,args) for name in names]
    if len(runs)==2:
        if all(run.get("task","generation")=="generation" and run.get("status","completed")=="completed" for run in runs):
            project_report(runs,Path(args.out)/"report.pdf")
        else:
            from .objective_report import project_task_report
            project_task_report(runs,Path(args.out)/"report.pdf")


if __name__=="__main__": main()
