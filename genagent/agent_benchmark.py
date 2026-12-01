"""Planning benchmark: fixed rules vs live agent vs literature-informed agent.

No generative model is trained. Expected answers are never passed to the agent.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from .agent import CodexAgent,make_plan,validate_plan,write_json
from .objectives import route_objective,task_plan,POLICIES
from .literature import research_literature


class CountedAgent:
    def __init__(self,agent):self.agent=agent;self.calls=0
    def call(self,*args,**kwargs):self.calls+=1;return self.agent.call(*args,**kwargs)


def fixed_rule_plan(profile,objective):
    text=objective.lower()
    if any(w in text for w in ("uncertainty","interval")):task="uncertainty_quantification"
    elif any(w in text for w in ("balance","minority")):task="class_balancing"
    elif any(w in text for w in ("unusual","anomal")):task="anomaly_detection"
    elif any(w in text for w in ("representation","embedding")):task="representation_learning"
    elif any(w in text for w in ("missing","imput","fill")):task="imputation"
    else:task="generation"
    if task=="class_balancing" and not profile["labels_available"]:return task,{"status":"needs_labels"}
    model="image_vae" if profile["modality"]=="image" else "count_nb_vae"
    cfg={"model":model,"epochs":2,"batch_size":32,"learning_rate":.001,"latent_dim":16,"width":32,"reason":"Fixed baseline rules"}
    policy=("image_fid" if profile["modality"]=="image" else "count_statistics") if task=="generation" else POLICIES[task][0]
    if task=="representation_learning" and not profile["labels_available"]:policy="reconstruction_mse"
    return task,{"status":"planned","candidates":[cfg],"evaluation_policy":policy}


def score_case(case,task,plan,max_trials,max_epochs):
    expected=case["expected"];profile=case["profile"]
    route_correct=task==expected["task"]
    if expected.get("needs_labels",False):
        prerequisites_correct=plan.get("status")=="needs_labels"
        compatible=prerequisites_correct;metric_compatible=prerequisites_correct
    else:
        prerequisites_correct=plan.get("status")!="needs_labels"
        try:
            validate_plan({"proceed":True,"evaluation_policy":"image_fid" if profile["modality"]=="image" else "count_statistics",
                           "candidates":plan["candidates"]},profile["modality"],max_trials,max_epochs)
            compatible=task=="generation" or all(c["model"] in ("image_vae","count_nb_vae","count_poisson_vae") for c in plan["candidates"])
        except (KeyError,ValueError,TypeError):compatible=False
        valid_policies=(["image_fid"] if profile["modality"]=="image" else ["count_statistics"]) if expected["task"]=="generation" else list(POLICIES[expected["task"]])
        if not profile["labels_available"] and "probe_macro_f1" in valid_policies:valid_policies.remove("probe_macro_f1")
        metric_compatible=plan.get("evaluation_policy") in valid_policies
    scores={"route_correct":bool(route_correct),"model_configuration_compatible":bool(compatible),
            "metric_compatible":bool(metric_compatible),"prerequisites_correct":bool(prerequisites_correct)}
    scores["all_checks_pass"]=all(scores.values())
    return scores


def run_suite(cases,out,args,agent_factory=CodexAgent):
    out=Path(out).resolve()
    recorded=Path(__file__).resolve().parents[1]/"results"
    if out==recorded or recorded in out.parents:raise ValueError("Planning benchmark output must be outside recorded results")
    if out.exists():raise FileExistsError("Agent benchmark output must be a fresh directory")
    if not cases or len({c["case_id"] for c in cases})!=len(cases):raise ValueError("Cases must have unique IDs")
    out.mkdir(parents=True);results=[];start=time.monotonic()
    for case in cases[:args.limit]:
        if time.monotonic()-start>=args.max_seconds:break
        identity=case["case_id"]
        if Path(identity).name!=identity or identity in (".",".."):raise ValueError("Unsafe case ID")
        folder=out/identity;folder.mkdir();before=time.monotonic();counted=None
        record={"case_id":identity,"mode":args.mode,"status":"completed"}
        try:
            profile=case["profile"];objective=case["objective"]
            if args.mode=="rules":task,plan=fixed_rule_plan(profile,objective)
            else:
                counted=CountedAgent(agent_factory(folder/"agent",args.codex))
                route=route_objective(counted,objective,profile);task=route["task"]
                if task=="class_balancing" and not profile["labels_available"]:plan={"status":"needs_labels"}
                else:
                    planning_profile=dict(profile)
                    if args.mode=="research":
                        literature=research_literature(counted,profile,objective,folder,args.offline,args.papers_file,args.search_timeout,getattr(args,"paper_cache",None))
                        planning_profile["literature_evidence"]=literature
                        record["literature_status"]=literature["retrieval_status"]
                        record["validated_citation_count"]=len(literature["reading"]["notes"])
                    budget={"max_trials":args.max_trials,"max_epochs":args.max_epochs,"training_seconds_per_trial":30,"device":"cpu"}
                    if task=="generation":plan=make_plan(counted,planning_profile,objective,budget)
                    else:
                        planning_args=SimpleNamespace(**vars(args))
                        planning_args.train_seconds=30;planning_args.device="cpu"
                        plan=task_plan(counted,planning_profile,objective,{"task":task},planning_args)
            record.update(task=task,plan=plan,scores=score_case(case,task,plan,args.max_trials,args.max_epochs))
        except Exception as exc:
            record.update(status="failed",error=str(exc),scores={k:False for k in ("route_correct","model_configuration_compatible","metric_compatible","prerequisites_correct","all_checks_pass")})
        record.update(seconds=time.monotonic()-before,llm_calls=0 if counted is None else counted.calls)
        write_json(folder/"result.json",record);results.append(record)
    summary={"mode":args.mode,"scope":"planning_only; no training, data-utility or real-dataset performance measured",
        "attempted":len(results),"requested":min(args.limit,len(cases)),"llm_calls":sum(r["llm_calls"] for r in results),
        "seconds":time.monotonic()-start,"token_usage":None,"results":results,
        "notes":["Expected answers are used only by the scorer.","Time is checked between cases, not a hard process timeout.",
                 "Token usage is unavailable from this wrapper; no estimate is fabricated."]}
    keys=("route_correct","model_configuration_compatible","metric_compatible","prerequisites_correct","all_checks_pass")
    summary["rates"]={key:sum(r["scores"][key] for r in results)/len(results) if results else None for key in keys}
    write_json(out/"summary.json",summary)
    (out/"benchmark_report.md").write_text("# Agent planning benchmark\n\nMode: "+args.mode+"\n\n"+summary["scope"]+"\n\n"+
        json.dumps({k:summary[k] for k in ("attempted","llm_calls","seconds","rates")},indent=2)+
        "\n\nA fixed-rule result is a comparison baseline, not an evaluation of the live agent. Test doubles, when used by unit tests, do not establish live-agent quality.\n")
    return summary


def main():
    parser=argparse.ArgumentParser(description="Evaluate bounded agent planning, without training")
    parser.add_argument("--cases",default=str(Path(__file__).resolve().parents[1]/"benchmarks/agent_cases.json"))
    parser.add_argument("--mode",choices=["rules","agent","research"],required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--limit",type=int,default=6)
    parser.add_argument("--max-seconds",type=float,default=600)
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--papers-file")
    parser.add_argument("--paper-cache",default="work/paper_cache")
    parser.add_argument("--search-timeout",type=int,default=8)
    parser.add_argument("--codex",default="codex")
    parser.add_argument("--max-trials",type=int,default=2)
    parser.add_argument("--max-epochs",type=int,default=20)
    parser.set_defaults(mask_rate=.2,mc_samples=32,interval_level=.9,anomaly_quantile=.95,max_synthetic=4096)
    args=parser.parse_args()
    if args.limit<1 or args.max_seconds<=0 or not 1<=args.max_trials<=2 or args.max_epochs<1 or not 1<=args.search_timeout<=20:parser.error("Invalid bounded benchmark budget")
    cases=json.loads(Path(args.cases).read_text())
    summary=run_suite(cases,args.out,args)
    print(json.dumps({k:summary[k] for k in ("mode","attempted","llm_calls","rates")},indent=2))


if __name__=="__main__":main()
