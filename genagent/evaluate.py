import os
from pathlib import Path
import numpy as np
import torch
from scipy import linalg


def count_statistics(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all() or (x<0).any() or not np.equal(x,np.floor(x)).all():
        raise ValueError("Evaluation requires finite nonnegative integer count matrices with >=2 cells.")
    return {"mean":x.mean(0),"variance":x.var(0,ddof=1),"zero_fraction":(x==0).mean(0),"library_size":x.sum(1)}


def count_metrics(real,synthetic):
    if real.shape[1]!=synthetic.shape[1]: raise ValueError("Gene identities/order must match.")
    a,b=count_statistics(real),count_statistics(synthetic)
    return {"mean_mse":float(np.mean((np.log10(1+a["mean"])-np.log10(1+b["mean"]))**2)),
            "variance_mse":float(np.mean((np.log10(1+a["variance"])-np.log10(1+b["variance"]))**2)),
            "zero_fraction_mse":float(np.mean((a["zero_fraction"]-b["zero_fraction"])**2))}


def fid_from_features(real,synthetic):
    """Standard FID formula, stable symmetric PSD square-root implementation."""
    a,b=np.asarray(real,dtype=np.float64),np.asarray(synthetic,dtype=np.float64)
    if len(a)<2 or len(b)<2 or a.shape[1]!=b.shape[1]: raise ValueError("Incompatible feature matrices")
    ma,mb=a.mean(0),b.mean(0)
    ca,cb=np.cov(a,rowvar=False),np.cov(b,rowvar=False)
    vals,vecs=linalg.eigh(ca,check_finite=True)
    root=(vecs*np.sqrt(np.maximum(vals,0)))@vecs.T
    middle=root@cb@root
    eigen=linalg.eigvalsh((middle+middle.T)*.5)
    value=float(np.sum((ma-mb)**2)+np.trace(ca)+np.trace(cb)-2*np.sqrt(np.maximum(eigen,0)).sum())
    if not np.isfinite(value) or value < -1e-4: raise FloatingPointError("Invalid FID")
    return max(value,0.)


class FIDEvaluator:
    def __init__(self,cache,device="cpu",batch_size=32):
        from pytorch_fid.inception import InceptionV3
        torch.hub.set_dir(str(Path(cache)/"torch"))
        self.model=InceptionV3([3],use_fid_inception=True).eval().to(device)
        self.device,self.batch_size=device,batch_size

    @torch.no_grad()
    def features(self,images,cache_file=None):
        if cache_file and Path(cache_file).exists(): return np.load(cache_file)
        values=[]
        for i in range(0,len(images),self.batch_size):
            x=torch.from_numpy(images[i:i+self.batch_size]).to(self.device)
            if x.shape[1]==1: x=x.repeat(1,3,1,1)
            if (x<0).any() or (x>1).any(): raise ValueError("FID inputs must be in [0,1]")
            values.append(self.model(x)[0].flatten(1).cpu().numpy())
            if i % (self.batch_size*20)==0:
                print(f"  FID features {min(i+self.batch_size,len(images))}/{len(images)}",flush=True)
        result=np.concatenate(values)
        if cache_file: np.save(cache_file,result)
        return result


def configure_plots(cache):
    os.environ.setdefault("MPLCONFIGDIR",str(Path(cache)/"matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","figure.dpi":140})
    return plt


def count_plots(real,synthetic,directory,cache):
    plt=configure_plots(cache)
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    a,b=count_statistics(real),count_statistics(synthetic)
    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    for ax,key in zip(axes,["mean","variance","zero_fraction"]):
        x,y=a[key],b[key]
        label=key.replace("_"," ")
        if key!="zero_fraction": x,y=np.log10(1+x),np.log10(1+y); label="log10(1 + "+label+")"
        ax.scatter(x,y,s=8,alpha=.5,color="#147d92")
        low,high=min(x.min(),y.min()),max(x.max(),y.max())
        ax.plot([low,high],[low,high],"--",color="#d07743",lw=1)
        ax.set(xlabel="Real "+label,ylabel="Synthetic "+label,title=key.replace("_"," ").title())
    fig.tight_layout(); fig.savefig(directory/"gene_statistics.png"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,3))
    ax.hist(np.log10(1+a["library_size"]),bins=25,alpha=.55,density=True,label="Real",color="#147d92")
    ax.hist(np.log10(1+b["library_size"]),bins=25,alpha=.55,density=True,label="Synthetic",color="#d07743")
    ax.set(xlabel="log10(1 + total counts across selected genes)",ylabel="Density",title="Cell total-count distribution")
    ax.legend(); fig.tight_layout(); fig.savefig(directory/"library_size.png"); plt.close(fig)


def image_plots(real,synthetic,train,directory,cache):
    plt=configure_plots(cache)
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    def show(ax,x):
        im=x.transpose(1,2,0)
        ax.imshow(im[:,:,0] if im.shape[2]==1 else im,cmap="gray",vmin=0,vmax=1); ax.axis("off")
    # Deterministic display indices, not chosen for appearance.
    rng=np.random.default_rng(907)
    ri=rng.choice(len(real),min(12,len(real)),False)
    si=rng.choice(len(synthetic),min(12,len(synthetic)),False)
    fig,axes=plt.subplots(2,len(ri),figsize=(11,2.5))
    for j in range(len(ri)): show(axes[0,j],real[ri[j]]); show(axes[1,j],synthetic[si[j]])
    fig.suptitle("Real reference (top) / generated samples (bottom)")
    fig.tight_layout(); fig.savefig(directory/"samples.png"); plt.close(fig)
    fig,axes=plt.subplots(2,6,figsize=(8,2.8))
    flat=train.reshape(len(train),-1)
    nearest=[]
    for j,idx in enumerate(si[:6]):
        distances=np.mean((flat-synthetic[idx].reshape(1,-1))**2,axis=1)
        best=int(distances.argmin()); nearest.append({"synthetic_index":int(idx),"train_index":best,"pixel_mse":float(distances[best])})
        show(axes[0,j],synthetic[idx]); show(axes[1,j],train[best])
    fig.suptitle("Generated (top) / nearest training image in pixel MSE (bottom)")
    fig.tight_layout(); fig.savefig(directory/"nearest_neighbors.png"); plt.close(fig)
    return nearest


def training_plot(history,path,cache):
    plt=configure_plots(cache)
    metadata={"epoch","samples_seen","seconds","partial_epoch","kl_weight","checkpoint_improved",
              "patience_reset","best_epoch","epochs_without_improvement"}
    keys=[k for k in history[0] if k not in metadata and not k.startswith("validation_")]
    if "validation_loss" in history[0]: keys.append("validation_loss")
    fig,axes=plt.subplots(1,len(keys),figsize=(4*len(keys),2.8),squeeze=False)
    for ax,key in zip(axes[0],keys):
        ax.plot([r["epoch"] for r in history],[r[key] for r in history],color="#147d92")
        if history[-1].get("best_epoch") is not None:
            ax.axvline(history[-1]["best_epoch"],color="#d07743",ls="--",lw=1,label="best checkpoint")
            ax.legend(fontsize=8)
        ax.set(xlabel="Epoch",title=key.replace("_"," "))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
