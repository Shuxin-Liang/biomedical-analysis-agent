"""Objective-specific tools. All fitting uses train; selection uses validation only."""
import json
import traceback
from pathlib import Path
import numpy as np
import torch
from .agent import CodexAgent, CONFIG, INTERPRET_SCHEMA, TEXT, TEXTS, obj, validate_plan, write_json
from .data import load_data, sha256, stratified_subset
from .models import ImageVAE, CountVAE, kl_normal
from .train import train_candidate, generate, restore, set_seed

TASKS = ("generation", "imputation", "anomaly_detection", "class_balancing",
         "representation_learning", "uncertainty_quantification")
POLICIES = {
    "imputation": ("masked_rmse", "masked_mae"),
    "anomaly_detection": ("proxy_roc_auc", "proxy_average_precision"),
    "class_balancing": ("augmented_macro_f1",),
    "representation_learning": ("probe_macro_f1", "reconstruction_mse"),
    "uncertainty_quantification": ("interval_score",),
}
MAXIMIZE = {"proxy_roc_auc", "proxy_average_precision", "probe_macro_f1", "augmented_macro_f1"}
ROUTE_SCHEMA = obj({"task": {"type":"string","enum":list(TASKS)}, "rationale":TEXT,
                    "scope_and_limitations":TEXTS})


def route_objective(agent, objective, profile, explicit="auto"):
    if explicit != "auto":
        return {"task":explicit,"rationale":"Explicit --task supplied by the user.","scope_and_limitations":[]}
    return agent.call("objective_route",
        "Map the user's objective to an implemented task, not a rejection. generation creates independent samples; "
        "imputation fills missing entries with a denoising VAE; anomaly_detection scores unusual observations and "
        "calibrates a held-out threshold; representation_learning exports VAE embeddings and evaluates them; "
        "uncertainty_quantification estimates conditional posterior-predictive intervals on hidden entries; "
        "class_balancing trains separate class VAEs and tests classifier augmentation. If imputation and uncertainty "
        "are both requested choose uncertainty_quantification, whose outputs also include conditional means. "
        "Class balancing requires labels, never invent biological classes. State any gap between the request and "
        "the tools, without claiming unimplemented causal, clinical, privacy or epistemic guarantees.",
        {"objective":objective,"profile":profile,"tasks":list(TASKS)},ROUTE_SCHEMA)


def baseline_mean(train, missing):
    known = ~missing
    return np.divide(np.where(known,train,0).sum(0,dtype=np.float64),known.sum(0),
                     out=np.zeros(train.shape[1:],dtype=np.float64),where=known.sum(0)>0).astype(np.float32)


def load_objective_data(name,args,directory):
    """Accept genuine NaNs in custom NPZs; fit all initialization on train only.

    Original missing masks are retained separately. NaN initialization is not used
    as a ground-truth target. Feature selection retains the original train-only rule.
    """
    original_missing = {}
    original_values = {}
    source = args.source
    notes=[]
    if source and Path(source).suffix.lower() == ".npz":
        with np.load(source,allow_pickle=False) as z:
            files={k:z[k] for k in z.files}
        suffix="images" if "train_images" in files else "counts"
        raw={s:np.asarray(files[f"{s}_{suffix}"]) for s in ("train","val","test")}
        if any(not np.isfinite(x).all() for x in raw.values()) or (suffix=="images" and raw["train"].dtype!=np.uint8):
            if any(np.isinf(x).any() for x in raw.values()): raise ValueError("Infinity is invalid; use NaN for missing values.")
            if suffix=="images":
                if any(x.ndim!=4 or x.shape[1:3]!=(28,28) or x.shape[3] not in (1,3) for x in raw.values()):
                    raise ValueError("Images must be NHWC 28x28 with 1 or 3 channels.")
                integer_images=raw["train"].dtype==np.uint8
                raw={s:x.astype(np.float32)/(255 if integer_images else 1) for s,x in raw.items()}
                if any(((x[np.isfinite(x)]<0)|(x[np.isfinite(x)]>1)).any() for x in raw.values()):
                    raise ValueError("Floating-point images with missing values must use [0,1].")
                labs=files.get("train_labels",np.zeros(len(raw["train"]),dtype=int))
                train_ids=stratified_subset(labs,args.train_cap,args.seed)
            else:
                raw={s:x.astype(np.float32) for s,x in raw.items()}
                if any(((x[np.isfinite(x)]<0)|(x[np.isfinite(x)]!=np.floor(x[np.isfinite(x)]))).any() for x in raw.values()):
                    raise ValueError("Observed counts must be nonnegative integers; NaNs are allowed.")
                train_ids=np.arange(min(args.train_cap or len(raw["train"]),len(raw["train"])))
            original_missing={s:np.isnan(x) for s,x in raw.items()}
            original_values=raw
            fill=baseline_mean(raw["train"][train_ids],original_missing["train"][train_ids])
            for s,x in raw.items():
                initialized=np.where(original_missing[s],fill,x)
                files[f"{s}_{suffix}"]=(np.rint(initialized*255).astype(np.uint8) if suffix=="images"
                                         else np.rint(initialized).astype(np.float32))
            initialized_path=directory/"initialized_source.npz"
            np.savez_compressed(initialized_path,**files)
            source=str(initialized_path)
            notes.append("Actual NaNs initialized from train-only feature means; original masks excluded from training targets and validation truth.")
    observed_train=None
    if original_missing and "train_counts" in files:
        observed_train=np.nan_to_num(original_values["train"][train_ids],nan=0.)
    data,labels,genes,profile,splits=load_data(name,args.cache,args.seed,args.train_cap,args.eval_cap,args.genes,source,
                                            gene_training_observed=observed_train)
    missing={s:np.zeros_like(x,dtype=bool) for s,x in data.items()}
    if original_missing:
        for s in data:
            ids=np.asarray(splits[s]["indices"])
            m=original_missing[s][ids]
            if profile["modality"]=="counts": m=m[:,splits["gene_indices"]]
            else:
                m=m.transpose(0,3,1,2)
                # Preserve the user's observed floating-point values, including precision.
                values=original_values[s][ids].transpose(0,3,1,2)
                data[s]=np.where(m,data[s],values).astype(np.float32)
            missing[s]=m
        profile["source_sha256"]=sha256(args.source)
        profile["min"]=float(data["train"].min());profile["max"]=float(data["train"].max())
    profile["actual_missing_fraction"]={s:float(m.mean()) for s,m in missing.items()}
    profile["preprocessing_notes"]=notes
    if "train" in labels:
        cls,n=np.unique(labels["train"],return_counts=True)
        profile["class_counts"]={str(c):int(v) for c,v in zip(cls,n)}
    if profile["modality"]=="counts":
        v=data["train"].var(0);m=data["train"].mean(0)
        profile["median_variance_to_mean"]=float(np.median(v/(m+1e-6)))
    return data,labels,genes,profile,splits,missing


def task_plan(agent,profile,objective,route,args):
    task=route["task"]
    policies=list(POLICIES[task])
    if (not profile["labels_available"] or len(profile.get("class_counts",{}))<2) and "probe_macro_f1" in policies: policies.remove("probe_macro_f1")
    allowed=["image_vae"] if profile["modality"]=="image" else ["count_nb_vae","count_poisson_vae"]
    schema=obj({"objective_interpretation":TEXT,"data_reasoning":TEXT,
        "candidates":{"type":"array","items":CONFIG},"evaluation_policy":{"type":"string","enum":policies},
        "evaluation_reason":TEXT,"downstream_use_plan":TEXT,"limitations":TEXTS})
    evidence={"objective":objective,"route":route,"profile":profile,"allowed_models":allowed,
        "evaluation_policies":policies,"budget":{"max_trials":args.max_trials,"max_epochs":args.max_epochs,
        "seconds_per_trial":args.train_seconds},"settings":task_settings(args)}
    instruction=("Plan executable tools for the selected objective; do not reject it because it is not generation. "
        "Use 1 to max_trials compatible VAE configurations. Image VAEs may be compared at different capacities. "
        "Explain family, observation model and every hyperparameter, plus how the objective changes evaluation and use. "
        "epochs 1..max_epochs, batch_size in [16,32,64,128], learning_rate 1e-5..0.003, "
        "width in [16,32,64,128,256], latent_dim in [8,16,32,64]. Training always uses final optimizer state "
        "under fixed epoch/time budget, not early stopping. Imputation and uncertainty use denoising training and "
        "fixed artificial masks on known validation entries, excluding real missing entries. Anomaly AUC/AP use "
        "controlled perturbations, not ground-truth biological anomalies; also score original observations. "
        "Representation may use a train-fitted supervised probe only when labels exist, otherwise reconstruction. "
        "Class balancing trains separate per-class VAEs within the per-trial budget and measures validation macro F1 "
        "against a real-only classifier. Predictive intervals include latent and observation variation, not calibrated "
        "epistemic uncertainty. Choose an evaluation policy before results are seen; no test-driven changes.")
    for attempt in range(2):
        plan=agent.call(f"task_plan_{attempt+1}",instruction,evidence,schema)
        try:
            compatible={"proceed":True,"evaluation_policy":"image_fid" if profile["modality"]=="image" else "count_statistics",
                        "candidates":plan["candidates"]}
            validate_plan(compatible,profile["modality"],args.max_trials,args.max_epochs)
            if any(c["model"] not in allowed for c in plan["candidates"]): raise ValueError("Objective requires an encoder and count/image likelihood: choose supported VAEs.")
            if plan["evaluation_policy"] not in policies: raise ValueError("Unsupported task evaluation policy")
            return plan
        except (ValueError,KeyError) as exc: evidence.update(previous_invalid_plan=plan,validation_error=str(exc))
    raise ValueError("Task plan invalid after one repair")


def task_settings(args):
    return {k:getattr(args,k) for k in ("mask_rate","mc_samples","interval_level","anomaly_quantile","max_synthetic")}


def hidden_mask(known,rate,seed):
    rng=np.random.default_rng(seed)
    flat=known.reshape(len(known),-1)
    result=(rng.random(flat.shape)<rate)&flat
    for i,row in enumerate(flat):
        ids=np.flatnonzero(row)
        if not len(ids): continue
        if not result[i].any(): result[i,ids[0]]=True
        if len(ids)>1 and result[i].sum()==len(ids): result[i,ids[-1]]=False
    return result.reshape(known.shape)


def latent_parameters(model,x):
    if isinstance(model,CountVAE):
        library=x.sum(1).clamp_min(1)
        h=model.encoder(torch.log1p(x/library[:,None]*1e4))
    elif isinstance(model,ImageVAE): h=model.encoder(x)
    else: raise TypeError("This objective needs a VAE encoder")
    return model.mu(h),model.lv(h).clamp(-12,8)


def conditional_distribution(model,context,z):
    if isinstance(model,CountVAE): return model.distribution(z,context.sum(1).clamp_min(1))
    mean=model.decoder(z)
    return torch.distributions.Normal(mean,model.sigma)


def denoising_adapter(missing,fill,rate):
    def loss(model,x,indices,beta):
        unknown=torch.from_numpy(missing[indices.numpy()]).to(x.device)
        fill_tensor=torch.as_tensor(fill,device=x.device)
        hidden=(torch.rand_like(x)<rate)&~unknown
        context=torch.where(hidden|unknown,fill_tensor,x)
        mu,lv=latent_parameters(model,context)
        z=mu+torch.exp(.5*lv)*torch.randn_like(mu)
        dist=conditional_distribution(model,context,z)
        nll=-(dist.log_prob(x)*~unknown).flatten(1).sum(1).mean()
        kl=kl_normal(mu,lv)
        return nll+beta*kl,{"observation_nll":nll.item(),"kl":kl.item()}
    return loss


@torch.no_grad()
def predictions(model,x,missing,fill,seed,draws=0,level=.9,batch=64):
    """Inference never receives hidden truth: x is replaced before encoding/decoding."""
    set_seed(seed);model.eval()
    means=[];lows=[];highs=[];embeddings=[]
    for start in range(0,len(x),batch):
        context=np.where(missing[start:start+batch],fill,x[start:start+batch]).astype(np.float32)
        t=torch.from_numpy(context).to(next(model.parameters()).device)
        mu,lv=latent_parameters(model,t)
        embeddings.append(mu.cpu().numpy())
        if draws:
            samples=[]
            for _ in range(draws):
                z=mu+torch.exp(.5*lv)*torch.randn_like(mu)
                y=conditional_distribution(model,t,z).sample()
                if isinstance(model,ImageVAE): y=y.clamp(0,1)
                samples.append(y.cpu().numpy())
            values=np.stack(samples)
            means.append(values.mean(0));lows.append(np.quantile(values,(1-level)/2,axis=0))
            highs.append(np.quantile(values,1-(1-level)/2,axis=0))
        else:
            dist=conditional_distribution(model,t,mu)
            means.append(dist.mean.cpu().numpy())
    result={"prediction":np.concatenate(means),"embedding":np.concatenate(embeddings)}
    if draws:result.update(lower=np.concatenate(lows),upper=np.concatenate(highs))
    if any(not np.isfinite(a).all() for a in result.values()): raise FloatingPointError("Non-finite task prediction")
    return result


def mask_metrics(truth,prediction,mask,baseline):
    if not mask.any(): raise ValueError("No known entries available for held-out evaluation")
    error=(prediction-truth)[mask];base=(np.broadcast_to(baseline,truth.shape)-truth)[mask]
    return {"masked_rmse":float(np.sqrt(np.mean(error.astype(np.float64)**2))),
            "masked_mae":float(np.mean(np.abs(error))),"baseline_rmse":float(np.sqrt(np.mean(base.astype(np.float64)**2))),
            "evaluated_entries":int(mask.sum())}


def interval_metrics(truth,lower,upper,mask,level):
    if not mask.any(): raise ValueError("No observed targets for interval evaluation")
    y,lo,hi=truth[mask],lower[mask],upper[mask]
    alpha=1-level
    score=(hi-lo)+2/alpha*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
    return {"coverage":float(np.mean((y>=lo)&(y<=hi))),"nominal_coverage":level,
            "mean_interval_width":float(np.mean(hi-lo)),"interval_score":float(np.mean(score))}


def observation_scores(x,prediction,counts):
    if counts:x,prediction=np.log1p(x),np.log1p(prediction)
    return np.mean((x-prediction).reshape(len(x),-1)**2,axis=1)


def anomaly_scores(model,x,missing,fill,seed):
    pred=predictions(model,x,missing,fill,seed)["prediction"]
    difference=(np.log1p(x)-np.log1p(pred))**2 if isinstance(model,CountVAE) else (x-pred)**2
    known=(~missing).reshape(len(x),-1)
    return np.divide(np.where(known,difference.reshape(len(x),-1),0).sum(1),known.sum(1),
                     out=np.full(len(x),np.nan),where=known.sum(1)>0)


def perturb(x,seed,counts):
    rng=np.random.default_rng(seed)
    y=x.copy();flat=y.reshape(len(y),-1)
    # A stress-test proxy only, never labelled as real anomalies.
    hit=rng.random(flat.shape)<.25
    if counts:flat[hit]+=rng.poisson(10,size=flat.shape)[hit]
    else:flat[hit]=rng.integers(0,2,size=flat.shape)[hit]
    return y


def train_probe(train_features,train_labels,features,labels):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score,balanced_accuracy_score
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,random_state=42))
    clf.fit(train_features,train_labels)
    predicted=clf.predict(features)
    return {"probe_macro_f1":float(f1_score(labels,predicted,average="macro",zero_division=0)),
            "probe_balanced_accuracy":float(balanced_accuracy_score(labels,predicted))}


def evaluate_task(task,model,data,labels,missing,fill,split,args,directory=None,threshold=None):
    from sklearn.metrics import roc_auc_score,average_precision_score
    x=data[split];unknown=missing[split];seed=args.seed+(1000 if split=="val" else 2000)
    outputs={}
    if task in ("imputation","uncertainty_quantification"):
        hidden=hidden_mask(~unknown,args.mask_rate,seed)
        pred=predictions(model,x,hidden|unknown,fill,seed,args.mc_samples if task=="uncertainty_quantification" else 0,args.interval_level)
        metrics=mask_metrics(x,pred["prediction"],hidden,fill)
        if task=="uncertainty_quantification":metrics.update(interval_metrics(x,pred["lower"],pred["upper"],hidden,args.interval_level))
        outputs={"heldout_mask":hidden,"heldout_prediction":pred["prediction"]}
        if "lower" in pred:outputs.update(heldout_lower=pred["lower"],heldout_upper=pred["upper"])
        if directory is not None:
            actual=predictions(model,x,unknown,fill,seed+1,args.mc_samples if task=="uncertainty_quantification" else 0,args.interval_level)
            outputs.update(imputed_values=np.where(unknown,actual["prediction"],x),actual_missing_mask=unknown)
            if isinstance(model,CountVAE):outputs["imputed_counts"]=np.rint(outputs["imputed_values"]).astype(np.int32)
            if "lower" in actual:outputs.update(lower=actual["lower"],upper=actual["upper"],conditional_mean=actual["prediction"])
            # Impute genuinely missing entries in every supplied split, not just the test subset.
            for other in ("train","val"):
                inferred=predictions(model,data[other],missing[other],fill,seed+3,
                    args.mc_samples if task=="uncertainty_quantification" else 0,args.interval_level)
                outputs[other+"_imputed_values"]=np.where(missing[other],inferred["prediction"],data[other])
                outputs[other+"_missing_mask"]=missing[other]
                if "lower" in inferred:
                    outputs[other+"_lower"]=inferred["lower"];outputs[other+"_upper"]=inferred["upper"]
    elif task=="anomaly_detection":
        scores=anomaly_scores(model,x,unknown,fill,seed)
        if not np.isfinite(scores).all(): raise ValueError("Cannot score an observation with no observed entries")
        corrupted=perturb(x,seed+17,isinstance(model,CountVAE))
        stress=anomaly_scores(model,corrupted,unknown,fill,seed)
        truth=np.r_[np.zeros(len(x)),np.ones(len(x))];combined=np.r_[scores,stress]
        metrics={"proxy_roc_auc":float(roc_auc_score(truth,combined)),
                 "proxy_average_precision":float(average_precision_score(truth,combined)),
                 "mean_original_score":float(scores.mean())}
        threshold=float(np.quantile(scores,args.anomaly_quantile)) if threshold is None else float(threshold)
        metrics.update(threshold=threshold,flagged_fraction=float(np.mean(scores>threshold)))
        outputs={"anomaly_scores":scores,"flags":scores>threshold,"threshold":np.array(threshold)}
    elif task=="representation_learning":
        pred=predictions(model,x,unknown,fill,seed)
        known=~unknown
        difference=(np.log1p(pred["prediction"])-np.log1p(x))**2 if isinstance(model,CountVAE) else (pred["prediction"]-x)**2
        if not known.any(): raise ValueError("No observed entries to evaluate reconstruction")
        metrics={"reconstruction_mse":float(difference[known].mean())}
        z=pred["embedding"];singular=np.linalg.svd(z-z.mean(0),compute_uv=False);weights=singular**2
        weights=weights/(weights.sum()+1e-12)
        metrics["latent_effective_rank"]=float(np.exp(-np.sum(weights*np.log(weights+1e-12)))) if weights.sum()>0 else 0.
        train_z=predictions(model,data["train"],missing["train"],fill,args.seed)["embedding"]
        if all(s in labels for s in ("train",split)) and len(np.unique(labels["train"]))>1:
            metrics.update(train_probe(train_z,labels["train"],z,labels[split]))
        outputs={"embedding":z}
        if directory is not None:
            outputs["train_embedding"]=train_z
            outputs["validation_embedding"]=predictions(model,data["val"],missing["val"],fill,args.seed+1000)["embedding"]
    else:raise ValueError(f"Unknown task: {task}")
    if directory is not None:
        directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/"task_outputs.npz",**outputs)
    return metrics


def balance_transform(train,synthetic,val,test,counts):
    """Fit a shared probe representation on REAL TRAIN only, not augmented/test data."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    arrays=[a.reshape(len(a),-1) for a in (train,synthetic,val,test)]
    if counts:arrays=[np.log1p(a) for a in arrays]
    scaler=StandardScaler().fit(arrays[0]);arrays=[scaler.transform(a) for a in arrays]
    k=min(32,arrays[0].shape[1],len(arrays[0])-1)
    pca=PCA(n_components=k,svd_solver="randomized",random_state=42).fit(arrays[0])
    return [pca.transform(a) for a in arrays]


def balance_counts(labels,cap):
    classes,n=np.unique(labels,return_counts=True)
    deficits=n.max()-n
    if deficits.sum()>cap:
        ideal=deficits*cap/deficits.sum();limited=np.floor(ideal).astype(int)
        order=np.argsort(-(ideal-limited),kind="stable")
        limited[order[:cap-limited.sum()]]+=1;deficits=limited
    return classes,deficits


def train_balanced_candidate(data,labels,cfg,directory,args,seed,missing=None,fill=None):
    classes,deficits=balance_counts(labels["train"],args.max_synthetic)
    synthetic=[];synthetic_labels=[];summaries=[]
    # Avoid an empty synthetic array in an already-balanced dataset. A no-op is a valid result.
    if not deficits.any():return None,{"status":"already_balanced","class_counts":{str(c):int((labels['train']==c).sum()) for c in classes}}
    active=int((deficits>0).sum())
    for j,(c,needed) in enumerate(zip(classes,deficits)):
        if not needed:continue
        train=data["train"][labels["train"]==c]
        if len(train)<2:raise ValueError(f"Class {c} has fewer than two training observations; a class-specific generator cannot be evaluated reliably.")
        class_missing=None if missing is None else missing["train"][labels["train"]==c]
        adapter=denoising_adapter(class_missing,fill,0.) if class_missing is not None and class_missing.any() else None
        model,summary=train_candidate(train,None,cfg,directory/f"class_{j:03d}",seed+j,args.device,max(.01,args.train_seconds/active),adapter)
        generated=generate(model,int(needed),args.device,seed+100+j,cfg["batch_size"])
        if data["train"].ndim==4:generated=np.rint(generated*255)/255
        synthetic.append(generated);synthetic_labels.append(np.full(int(needed),c,dtype=labels["train"].dtype))
        summaries.append({"class":str(c),"synthetic_n":int(needed),"training":summary})
        del model
    x=np.concatenate(synthetic);y=np.concatenate(synthetic_labels)
    np.savez_compressed(directory/"balanced_synthetic.npz",samples=x,labels=y)
    return (x,y),{"class_models":summaries,"synthetic_n":len(x),"budget_seconds_per_class":args.train_seconds/active}


def balance_evaluation(data,labels,synthetic,split,counts):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score,balanced_accuracy_score
    x,y=synthetic
    # Passing the requested split only prevents test data from entering validation evaluation.
    real_z,fake_z,evaluation_z,_=balance_transform(data["train"],x,data[split],data[split],counts)
    base=LogisticRegression(max_iter=400,random_state=42).fit(real_z,labels["train"])
    aug=LogisticRegression(max_iter=400,random_state=42).fit(np.concatenate([real_z,fake_z]),np.concatenate([labels["train"],y]))
    a,b=base.predict(evaluation_z),aug.predict(evaluation_z)
    return {"baseline_macro_f1":float(f1_score(labels[split],a,average="macro",zero_division=0)),
            "augmented_macro_f1":float(f1_score(labels[split],b,average="macro",zero_division=0)),
            "augmented_balanced_accuracy":float(balanced_accuracy_score(labels[split],b))}


def report_filename(name):
    return "generated_report_1.pdf" if name=="pathmnist" else "generated_report_2.pdf" if name=="pbmc3k" else "generated_report.pdf"


def run_objective_dataset(name,args,*, decision_client=None, prepared=None):
    from .objective_report import objective_report
    directory=Path(args.out).resolve()/name;directory.mkdir(parents=True,exist_ok=True)
    manifest=directory/"task_config.json"
    config={k:v for k,v in vars(args).items() if k not in ("resume","out","cache")};config["dataset"]=name
    if manifest.exists() and (not args.resume or json.loads(manifest.read_text())!=config):
        raise ValueError("Existing run/configuration mismatch; choose a fresh --out or resume the same task.")
    data,labels,genes,profile,splits,missing=(prepared if prepared is not None else load_objective_data(name,args,directory))
    objective=args.objective or args.task.replace("_"," ")
    agent=decision_client if decision_client is not None else CodexAgent(directory/"agent",args.codex)
    route_path=directory/"objective_route.json"
    route=json.loads(route_path.read_text()) if args.resume and route_path.exists() else route_objective(agent,objective,profile,args.task)
    if route["task"] not in TASKS:raise ValueError("Invalid task routing result")
    write_json(route_path,route)
    if route["task"]=="generation":
        if any(m.any() for m in missing.values()):raise ValueError("Data contain NaNs; choose imputation before independent generation.")
        from .pipeline import run_generation
        return run_generation(name,args)
    task=route["task"]
    if args.resume and (directory/"run_summary.json").exists():
        run=json.loads((directory/"run_summary.json").read_text());run["directory"]=str(directory)
        if run["profile"]["source_sha256"]!=profile["source_sha256"]:raise ValueError("Source changed")
        objective_report(run,Path(args.out)/report_filename(name));return run
    old_profile=directory/"dataset_profile.json"
    if args.resume and old_profile.exists() and json.loads(old_profile.read_text())["source_sha256"]!=profile["source_sha256"]:
        raise ValueError("Source changed since the original run")
    write_json(manifest,config);write_json(directory/"dataset_profile.json",profile);write_json(directory/"split_manifest.json",splits)
    if genes is not None:(directory/"gene_names.txt").write_text("\n".join(genes)+"\n")
    fill=baseline_mean(data["train"],missing["train"])
    np.save(directory/"train_feature_means.npy",fill)
    settings=task_settings(args)
    run={"directory":str(directory),"dataset":name,"task":task,"objective":objective,"seed":args.seed,
         "profile":profile,"route":route,"settings":settings,"trials":[],"test_results":[],"status":"completed",
         "limitations":["Fixed epoch/time budget; final optimizer state. One seed per candidate.",
            "Validation selects candidates; the selected candidate alone is evaluated on test. No test-driven retuning."]}
    if task=="class_balancing" and (not profile["labels_available"] or not all(s in labels for s in data)):
        run.update(status="needs_labels",plan={"objective_interpretation":objective},
                   interpretation={"findings":["Class balancing requires actual train, validation and test class labels; none were invented."],
                   "recommendations":["Supply train_labels, val_labels and test_labels in the NPZ, then rerun the same objective in a fresh output folder."],
                   "limitations":["No class-specific generator or classifier-utility result was produced without labels."]})
        write_json(directory/"interpretation.json",run["interpretation"]);write_json(directory/"run_summary.json",run);objective_report(run,Path(args.out)/report_filename(name));return run
    plan_path=directory/"objective_plan.json"
    plan=json.loads(plan_path.read_text()) if args.resume and plan_path.exists() else task_plan(agent,profile,objective,route,args)
    run["plan"]=plan;write_json(plan_path,plan)
    write_json(directory/"evaluation_protocol.json",{"task":task,"policy":plan["evaluation_policy"],"settings":settings,
               "validation_only_selection":True,"test_used_for_selection":False,"checkpoint":"final optimizer state"})
    if task=="anomaly_detection":run["limitations"].append("AUC/AP use injected perturbations as a proxy, not annotated real anomalies. Flagged observations need expert review.")
    if task=="uncertainty_quantification":run["limitations"].append("Posterior-predictive intervals are evaluated on hidden known entries; they are not epistemic confidence or clinical guarantees.")
    if task in ("imputation","uncertainty_quantification"):
        run["limitations"].append("Artificial random masking may not match the real missingness process. Genuine missing entries have no observed ground truth.")
    if profile["modality"]=="counts":run["limitations"].append("Results cover train-selected genes and this cell split, not complete transcriptomes or unseen donors.")
    synthetic_by_trial={}
    for i,cfg in enumerate(plan["candidates"]):
        trial_id=f"trial_{i+1:02d}";folder=directory/"trials"/trial_id;folder.mkdir(parents=True,exist_ok=True)
        record={"trial_id":trial_id,"config":cfg,"status":"ok"}
        try:
            if task=="class_balancing":
                synthetic,summary=train_balanced_candidate(data,labels,cfg,folder,args,args.seed+i,missing,fill)
                if synthetic is None:
                    record.update(status="not_needed",training=summary,metrics={})
                else:
                    synthetic_by_trial[trial_id]=synthetic
                    record.update(training=summary,metrics=balance_evaluation(data,labels,synthetic,"val",profile["modality"]=="counts"))
            else:
                adapter=denoising_adapter(missing["train"],fill,args.mask_rate if task in ("imputation","uncertainty_quantification") else 0.) if (missing["train"].any() or task in ("imputation","uncertainty_quantification")) else None
                model,summary=train_candidate(data["train"],None,cfg,folder,args.seed+i,args.device,args.train_seconds,adapter)
                metrics=evaluate_task(task,model,data,labels,missing,fill,"val",args)
                record.update(training=summary,metrics=metrics)
                del model
        except Exception as exc:
            record.update(status="failed",error=str(exc),metrics={});(folder/"error.txt").write_text(traceback.format_exc())
        write_json(folder/"result.json",record);run["trials"].append(record)
        write_json(directory/"validation_results.json",run["trials"])
    ok=[r for r in run["trials"] if r["status"]=="ok"]
    if not ok:
        run["status"]="not_needed" if any(r["status"]=="not_needed" for r in run["trials"]) else "failed"
        run["interpretation"]={"findings":["Classes are already balanced; no augmentation was needed." if run["status"]=="not_needed" else "No candidate produced valid validation metrics. Inspect trial errors."],"recommendations":["Use the recorded diagnostic; no success or utility claim is made."],"limitations":[]}
    else:
        metric=plan["evaluation_policy"]
        chosen=(max if metric in MAXIMIZE else min)(ok,key=lambda r:r["metrics"][metric])
        selection={"selected_trials":[chosen["trial_id"]],"metric":metric,"direction":"maximize" if metric in MAXIMIZE else "minimize",
                   "selection_reason":"Predeclared task metric on validation; selection frozen before test.","validation_value":chosen["metrics"][metric]}
        if task=="class_balancing":selection["recommend_augmentation"]=chosen["metrics"][metric]>chosen["metrics"]["baseline_macro_f1"]
        write_json(directory/"selection.json",selection);run["review"]=selection
        final=directory/"final"/chosen["trial_id"];final.mkdir(parents=True,exist_ok=True)
        if task=="class_balancing":
            synthetic=synthetic_by_trial[chosen["trial_id"]]
            metrics=balance_evaluation(data,labels,synthetic,"test",profile["modality"]=="counts")
            np.savez_compressed(final/"balanced_training_data.npz",samples=np.concatenate([data["train"],synthetic[0]]),
                                labels=np.concatenate([labels["train"],synthetic[1]]),
                                is_synthetic=np.r_[np.zeros(len(data["train"]),dtype=bool),np.ones(len(synthetic[0]),dtype=bool)])
            run["limitations"].append("Class-specific VAEs approximate conditioning. Augmentation is recommended only if validation macro F1 improves over real-only training.")
        else:
            model=restore(directory/"trials"/chosen["trial_id"]/"checkpoint.pt",data["train"],args.device)
            threshold=chosen["metrics"].get("threshold") if task=="anomaly_detection" else None
            metrics=evaluate_task(task,model,data,labels,missing,fill,"test",args,final,threshold)
            if genes is not None:np.save(final/"gene_names.npy",genes)
            del model
        run["test_results"]=[{"trial_id":chosen["trial_id"],"metrics":metrics}];write_json(final/"result.json",run["test_results"][0])
        run["interpretation"]=agent.call("task_interpretation",
            "Write findings, concrete downstream recommendations and limitations using measured evidence only. "
            "The selected objective was executed by tools. Compare against any baseline and do not promise gains. "
            "Anomaly proxy labels are synthetic perturbations, not true disease labels. Masked-entry interval coverage "
            "is empirical, not epistemic certainty. For balancing honor recommend_augmentation, which uses validation only. "
            "Keep frozen selection despite test results. State any failed candidates and requested capabilities not verified.",
            {"task":task,"objective":objective,"profile":profile,"plan":plan,"validation":run["trials"],
             "selection":selection,"test_results":run["test_results"],"limitations":run["limitations"]},INTERPRET_SCHEMA)
    write_json(directory/"interpretation.json",run["interpretation"])
    write_json(directory/"run_summary.json",run)
    objective_report(run,Path(args.out)/report_filename(name))
    return run
