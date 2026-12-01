"""Fixed epoch/time-budget training, matching the supplied recorded experiment."""
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .models import build_model, ImageGAN
from .agent import write_json


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def train_candidate(train, validation, cfg, directory, seed, device="cpu", max_seconds=180,
                    loss_adapter=None):
    """Use the final optimizer state. Validation is reserved for candidate selection.

    loss_adapter is used only by denoising tasks, and receives training indices so
    originally missing entries never become invented training targets.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = build_model(cfg["model"], train.shape[1:], cfg, train).to(device)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(train), torch.arange(len(train)))
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=0, generator=torch.Generator().manual_seed(seed))
    if isinstance(model, ImageGAN):
        go = torch.optim.Adam(model.generator.parameters(), lr=cfg["learning_rate"], betas=(.5,.999))
        do = torch.optim.Adam(model.discriminator.parameters(), lr=cfg["learning_rate"], betas=(.5,.999))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    start, history, steps = time.monotonic(), [], 0
    budget_stop = False
    for epoch in range(cfg["epochs"]):
        model.train()
        sums, seen = {}, 0
        beta = min(1., (epoch+1)/max(1, cfg["epochs"]//3))
        for x, indices in loader:
            if steps and time.monotonic()-start >= max_seconds:
                budget_stop = True
                break
            x = x.to(device)
            if isinstance(model, ImageGAN):
                do.zero_grad(set_to_none=True)
                fake = model.sample(len(x), device)
                real_logits, fake_logits = model.discriminator(x), model.discriminator(fake.detach())
                dl = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
                if not torch.isfinite(dl): raise FloatingPointError("Non-finite discriminator loss")
                dl.backward()
                torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(),10.,error_if_nonfinite=True)
                do.step()
                for p in model.discriminator.parameters(): p.requires_grad_(False)
                go.zero_grad(set_to_none=True)
                logits = model.discriminator(model.sample(len(x),device))
                gl = F.binary_cross_entropy_with_logits(logits,torch.ones_like(logits))
                if not torch.isfinite(gl): raise FloatingPointError("Non-finite generator loss")
                gl.backward()
                torch.nn.utils.clip_grad_norm_(model.generator.parameters(),10.,error_if_nonfinite=True)
                go.step()
                for p in model.discriminator.parameters(): p.requires_grad_(True)
                values = {"generator_loss": gl.item(), "discriminator_loss": dl.item()}
            else:
                opt.zero_grad(set_to_none=True)
                loss, values = model.loss(x,beta) if loss_adapter is None else loss_adapter(model,x,indices,beta)
                if not torch.isfinite(loss): raise FloatingPointError("Non-finite training objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
                opt.step()
                values["loss"] = loss.item()
                if "kl" in values: values["kl_weight"] = beta
            seen += len(x)
            steps += 1
            for key, value in values.items(): sums[key] = sums.get(key,0.)+value*len(x)
        if seen:
            row = {"epoch": epoch+1, "samples_seen": seen, "seconds": time.monotonic()-start,
                   "partial_epoch": budget_stop, **{k:v/seen for k,v in sums.items()}}
            history.append(row)
            write_json(directory/"training_history.json",history)
            print(f"  {cfg['model']} epoch={epoch+1} seconds={row['seconds']:.1f}",flush=True)
        if budget_stop: break
    if not steps: raise RuntimeError("No optimizer step completed")
    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    torch.save({"config":cfg,"shape":list(train.shape[1:]),"state":state},directory/"checkpoint.pt")
    summary = {"steps":steps,"epochs_recorded":len(history),"seconds":time.monotonic()-start,
        "budget_stopped":budget_stop,"seed":seed,"device":device,
        "selection_checkpoint":"last optimizer step; fixed epoch/time budget, no training-loss comparison between families"}
    if loss_adapter is not None: summary["training_mode"] = "denoising; loss excludes originally missing targets"
    write_json(directory/"training_summary.json",summary)
    return model,summary


@torch.no_grad()
def generate(model,n,device,seed,batch_size=64):
    set_seed(seed)
    model.eval()
    chunks=[]
    for start in range(0,n,batch_size):
        y=model.sample(min(batch_size,n-start),device).cpu().numpy()
        if not np.isfinite(y).all(): raise FloatingPointError("Non-finite generated samples")
        chunks.append(y)
    return np.concatenate(chunks)


def restore(path,train,device):
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
    model=build_model(ckpt["config"]["model"],ckpt["shape"],ckpt["config"],train)
    model.load_state_dict(ckpt["state"])
    return model.to(device)
