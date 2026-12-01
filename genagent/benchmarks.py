"""Simple validation-only baselines, isolated from the original training pipeline."""
import time
from pathlib import Path
import numpy as np
from .agent import TEXT,TEXTS,obj
from .evaluate import count_metrics
from .objectives import (baseline_mean,hidden_mask,mask_metrics,interval_metrics,perturb,train_probe,
                         balance_transform,balance_counts)

CATALOG={
    "train_mean":{"tasks":["imputation"],"description":"Per-feature training mean; no fitted generative model"},
    "train_median":{"tasks":["imputation"],"description":"Per-feature training median"},
    "knn_imputer":{"tasks":["imputation"],"description":"KNN imputer fitted only to train; bounded pairwise work"},
    "pca_anomaly":{"tasks":["anomaly_detection"],"description":"Train-fitted PCA residual scores; proxy AUC/AP"},
    "isolation_forest":{"tasks":["anomaly_detection"],"description":"Train-fitted Isolation Forest; identical perturbation proxy"},
    "pca_representation":{"tasks":["representation_learning"],"description":"Train-fitted PCA, reconstruction and same supervised probe when labels exist"},
    "empirical_intervals":{"tasks":["uncertainty_quantification"],"description":"Unconditional per-feature training quantiles; same hidden-entry score"},
    "real_only_classifier":{"tasks":["class_balancing"],"description":"Real-only logistic classifier"},
    "class_weighted_classifier":{"tasks":["class_balancing"],"description":"Class-weighted logistic classifier; no synthetic observations"},
    "random_oversampling":{"tasks":["class_balancing"],"description":"Minority-class resampling; same augmentation cap and classifier"},
    "independent_poisson":{"tasks":["generation"],"modality":"counts","description":"Independent Poisson genes fitted to train means"},
    "independent_nb":{"tasks":["generation"],"modality":"counts","description":"Independent method-of-moments NB genes; Poisson when not overdispersed"},
    "training_resampling":{"tasks":["generation"],"description":"Sample training rows with replacement; a reference that copies data, not a privacy-preserving generator"},
}
SPEC=obj({"baseline_id":{"type":"string","enum":list(CATALOG)},"reason":TEXT,
          "neighbors":{"type":"integer"},"components":{"type":"integer"},"forest_trees":{"type":"integer"}})
BASELINE_SCHEMA=obj({"selected":{"type":"array","items":SPEC},"excluded":TEXTS,"decision_reason":TEXT})


def available_baselines(profile,task):
    available={};excluded={};shape=profile["sample_shape"];features=int(np.prod(shape))
    work=profile["train_n"]*profile["validation_n"]*features
    for name,entry in CATALOG.items():
        if task not in entry["tasks"] or entry.get("modality",profile["modality"])!=profile["modality"]:continue
        reason=None
        if task=="class_balancing" and not profile["labels_available"]:reason="Actual class labels are required"
        if name=="knn_imputer" and work>500_000_000:reason="Pairwise-work bound exceeded"
        if name.startswith("pca_") and min(features,profile["train_n"])<2:reason="PCA requires at least two rows and features"
        if reason:excluded[name]=reason
        else:available[name]=entry
    return available,excluded


def validate_baseline_plan(plan,available,max_baselines):
    selected=plan["selected"]
    if not available and not selected:return plan
    if not 1<=len(selected)<=max_baselines:raise ValueError("Baseline count outside declared budget")
    ids=[s["baseline_id"] for s in selected]
    if len(set(ids))!=len(ids) or not set(ids).issubset(available):raise ValueError("Unknown, duplicate or incompatible baseline")
    for s in selected:
        if s["neighbors"] not in (3,5,10) or s["components"] not in (8,16,32) or s["forest_trees"] not in (50,100):
            raise ValueError("Baseline hyperparameters outside bounded tool space")
    return plan


def plan_baselines(agent,profile,objective,task,literature,max_baselines=3):
    available,excluded=available_baselines(profile,task)
    evidence={"profile":profile,"objective":objective,"task":task,"available_baselines":available,
              "excluded_by_tool":excluded,"literature":literature,"max_baselines":max_baselines}
    for attempt in range(2):
        plan=agent.call(f"baseline_plan_{attempt+1}","Choose useful simple controls for this data and objective, within max_baselines. "
            "Select from available_baselines only. Explain exclusions and how baselines test whether generative modelling is useful. "
            "Use neighbors in [3,5,10], components in [8,16,32], forest_trees in [50,100]; only relevant fields are used. "
            "If none are available, selected must be empty and explain missing prerequisites. "
            "Use literature only at its recorded evidence level; no full-text or unsupported claims. Existing model selection remains frozen.",
            evidence,BASELINE_SCHEMA)
        try:return validate_baseline_plan(plan,available,max_baselines)
        except (KeyError,ValueError) as exc:
            if attempt:raise
            evidence.update(previous_invalid_plan=plan,validation_error=str(exc))


def feature_matrix(x,counts):
    matrix=x.reshape(len(x),-1)
    return np.log1p(matrix) if counts else matrix


def pca_features(train,val,counts,components):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    t,v=feature_matrix(train,counts),feature_matrix(val,counts)
    scaler=StandardScaler().fit(t);t=scaler.transform(t);v=scaler.transform(v)
    k=min(components,t.shape[1],len(t)-1)
    pca=PCA(n_components=k,svd_solver="randomized",random_state=42).fit(t)
    train_z=pca.transform(t);val_z=pca.transform(v)
    restored=scaler.inverse_transform(pca.inverse_transform(val_z))
    return train_z,val_z,restored,k


def image_diagnostics(real,synthetic):
    # Explicitly named pixel diagnostics. They are never substituted for FID.
    return {"image_channel_mean_mse":float(np.mean((real.mean((0,2,3))-synthetic.mean((0,2,3)))**2)),
            "image_pixel_variance_mse":float(np.mean((real.var(0)-synthetic.var(0))**2))}


def independent_counts(train,n,rng,nb):
    mean=train.mean(0,dtype=np.float64)
    if not nb:return rng.poisson(mean,size=(n,len(mean))).astype(np.float32)
    variance=train.var(0,ddof=1,dtype=np.float64);over=variance>mean+1e-8
    result=rng.poisson(mean,size=(n,len(mean)))
    if over.any():
        theta=np.clip(mean[over]**2/(variance[over]-mean[over]),1e-5,1e8)
        result[:,over]=rng.negative_binomial(theta,theta/(theta+mean[over]),size=(n,int(over.sum())))
    return result.astype(np.float32)


def anomaly_metrics(scores,stress,quantile):
    from sklearn.metrics import roc_auc_score,average_precision_score
    y=np.r_[np.zeros(len(scores)),np.ones(len(stress))];both=np.r_[scores,stress]
    threshold=float(np.quantile(scores,quantile))
    return {"proxy_roc_auc":float(roc_auc_score(y,both)),"proxy_average_precision":float(average_precision_score(y,both)),
            "threshold":threshold,"flagged_fraction":float(np.mean(scores>threshold))}


def classifier_metrics(data,labels,method,cap,seed,counts):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score,balanced_accuracy_score
    train,val=data["train"],data["val"];y=labels["train"]
    # All shared preprocessing is fitted to real train, including oversampling.
    train_z,_,val_z,_=balance_transform(train,train[:2],val,val,counts)
    augmented_z,augmented_y=train_z,y
    if method=="random_oversampling":
        rng=np.random.default_rng(seed);classes,deficits=balance_counts(y,cap)
        extra=[rng.choice(np.flatnonzero(y==c),int(n),replace=True) for c,n in zip(classes,deficits) if n]
        if extra:
            ids=np.concatenate(extra);augmented_z=np.concatenate([train_z,train_z[ids]])
            augmented_y=np.concatenate([y,y[ids]])
    clf=LogisticRegression(max_iter=400,random_state=42,class_weight="balanced" if method=="class_weighted_classifier" else None)
    clf.fit(augmented_z,augmented_y);predicted=clf.predict(val_z)
    return {"augmented_macro_f1":float(f1_score(labels["val"],predicted,average="macro",zero_division=0)),
            "augmented_balanced_accuracy":float(balanced_accuracy_score(labels["val"],predicted)),
            "extra_training_rows":int(len(augmented_y)-len(y))}


def execute_baseline(spec,task,data,labels,missing,settings,seed,directory,image_evaluator=None):
    name=spec["baseline_id"];train,val=data["train"],data["val"];counts=train.ndim==2
    fill=baseline_mean(train,missing["train"]);known=~missing["val"]
    evaluated_seed=seed+1000;rng=np.random.default_rng(evaluated_seed)
    actual_parameters={};outputs={}
    if task=="generation":
        if name=="training_resampling":synthetic=train[rng.integers(0,len(train),size=len(val))].copy()
        else:synthetic=independent_counts(train,len(val),rng,name=="independent_nb")
        metrics=count_metrics(val,synthetic) if counts else image_diagnostics(val,synthetic)
        if not counts and image_evaluator is not None:
            from .evaluate import fid_from_features
            real=image_evaluator.features(val);fake=image_evaluator.features(synthetic)
            metrics["fid"]=fid_from_features(real,fake)
        outputs["samples"]=synthetic
    elif task=="imputation":
        mask=hidden_mask(known,settings["mask_rate"],evaluated_seed)
        if name=="train_mean":prediction=np.broadcast_to(fill,val.shape)
        elif name=="train_median":
            raw=np.where(missing["train"],np.nan,train)
            with np.errstate(all="ignore"):median=np.nanmedian(raw,axis=0)
            median=np.where(np.isfinite(median),median,fill);prediction=np.broadcast_to(median,val.shape)
        else:
            from sklearn.impute import KNNImputer
            training=np.where(missing["train"],np.nan,train).reshape(len(train),-1)
            context=np.where(mask|missing["val"],np.nan,val).reshape(len(val),-1)
            neighbors=min(spec["neighbors"],len(train));imputer=KNNImputer(n_neighbors=neighbors,keep_empty_features=True).fit(training)
            prediction=imputer.transform(context).reshape(val.shape);actual_parameters["neighbors"]=neighbors
        metrics=mask_metrics(val,prediction,mask,fill);outputs={"prediction":prediction,"evaluation_mask":mask}
    elif task=="uncertainty_quantification":
        raw=np.where(missing["train"],np.nan,train);alpha=1-settings["interval_level"]
        bounds=np.nanquantile(raw,[alpha/2,1-alpha/2],axis=0)
        lower=np.broadcast_to(np.where(np.isfinite(bounds[0]),bounds[0],fill),val.shape)
        upper=np.broadcast_to(np.where(np.isfinite(bounds[1]),bounds[1],fill),val.shape)
        mask=hidden_mask(known,settings["mask_rate"],evaluated_seed)
        metrics=interval_metrics(val,lower,upper,mask,settings["interval_level"])
        metrics.update(mask_metrics(val,np.broadcast_to(fill,val.shape),mask,fill))
        outputs={"lower":lower,"upper":upper,"evaluation_mask":mask}
    elif task=="representation_learning":
        tz,vz,reconstructed,k=pca_features(train,val,counts,spec["components"])
        truth=feature_matrix(val,counts);error=(reconstructed-truth).reshape(val.shape)**2
        metrics={"reconstruction_mse":float(error[known].mean())};actual_parameters["components"]=k
        if all(s in labels for s in ("train","val")) and len(np.unique(labels["train"]))>1:
            metrics.update(train_probe(tz,labels["train"],vz,labels["val"]))
        outputs={"train_embedding":tz,"validation_embedding":vz}
    elif task=="anomaly_detection":
        if not known.reshape(len(val),-1).any(1).all():raise ValueError("Anomaly scoring requires at least one observed entry per observation")
        corrupt=perturb(val,evaluated_seed+17,counts)
        if name=="isolation_forest":
            from sklearn.preprocessing import StandardScaler
            from sklearn.ensemble import IsolationForest
            t=feature_matrix(train,counts);v=feature_matrix(val,counts);c=feature_matrix(corrupt,counts)
            scaler=StandardScaler().fit(t);forest=IsolationForest(n_estimators=spec["forest_trees"],random_state=seed,n_jobs=1).fit(scaler.transform(t))
            scores=-forest.score_samples(scaler.transform(v));stress=-forest.score_samples(scaler.transform(c))
            actual_parameters["forest_trees"]=spec["forest_trees"]
        else:
            # Fit PCA once on train and transform both reference and perturbations.
            combined=np.concatenate([val,corrupt]);_,_,recon,k=pca_features(train,combined,counts,spec["components"])
            errors=(feature_matrix(combined,counts)-recon)**2
            observed=np.concatenate([known,known]).reshape(len(combined),-1)
            all_scores=np.divide(np.where(observed,errors,0).sum(1),observed.sum(1),out=np.zeros(len(combined)),where=observed.sum(1)>0)
            scores,stress=all_scores[:len(val)],all_scores[len(val):];actual_parameters["components"]=k
        metrics=anomaly_metrics(scores,stress,settings["anomaly_quantile"])
        outputs={"validation_scores":scores,"perturbation_scores":stress}
    elif task=="class_balancing":metrics=classifier_metrics(data,labels,name,settings["max_synthetic"],seed,counts)
    else:raise ValueError("Unsupported benchmark task")
    if any(not np.isfinite(v) for v in metrics.values()):raise FloatingPointError("Non-finite baseline result")
    if outputs:np.savez_compressed(Path(directory)/"baseline_outputs.npz",**outputs)
    return metrics,actual_parameters


def execute_benchmarks(plan,task,data,labels,missing,settings,seed,out,seconds=120,image_evaluator=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);results=[];start=time.monotonic()
    # The data boundary is deliberate: no test split may enter a baseline tool.
    if set(data)!={"train","val"} or set(missing)!={"train","val"} or "test" in labels:
        raise ValueError("Benchmarks accept train/validation only")
    for spec in plan["selected"]:
        name=spec["baseline_id"];folder=out/name;folder.mkdir(parents=True,exist_ok=True)
        record={"baseline_id":name,"status":"ok","reason":spec["reason"],"validation_n":len(data["val"])}
        before=time.monotonic()
        if before-start>=seconds:record.update(status="skipped_budget",metrics={})
        else:
            try:
                metrics,parameters=execute_baseline(spec,task,data,labels,missing,settings,seed,folder,image_evaluator)
                record.update(metrics=metrics,parameters=parameters)
            except Exception as exc:record.update(status="failed",error=str(exc),metrics={})
        record["seconds"]=time.monotonic()-before;results.append(record)
    return {"status":"completed","results":results,"selection_unchanged":True,
            "budget_note":"Time checked between baseline tools; this is not a hard process timeout."}
