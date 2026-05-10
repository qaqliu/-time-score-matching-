import numpy as np
import json
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.autograd as autograd
from torch.distributions import Normal, Independent, Categorical, MixtureSameFamily
from transformers import get_cosine_schedule_with_warmup
from scipy.integrate import solve_ivp
from functools import partial
import matplotlib.pyplot as plt
from datasets import get_dataset
from prob_paths import get_path
from models import get_model
from losses import make_ctsm_sb_loss, make_ctsmv_sb_loss, make_tsm_sb_loss
from utils import Timer
import os

def make_val_data(dim, k, device, n=5000):
    """Generate validation mesh and precompute true log ratios (seed=1)."""
    torch.manual_seed(1)
    mix = Categorical(torch.full((2,), 0.5))
    sigma = math.sqrt(4.0 / (4.0 + k ** 2))
    half_delta_mu = 0.5 * k * sigma
    mu0, mu1 = 2.0, -2.0

    comp_p = Independent(Normal(torch.stack([
        torch.full((dim,), mu0 - half_delta_mu),
        torch.full((dim,), mu0 + half_delta_mu),
    ], dim=0), torch.full((2, dim), sigma)), 1)
    p = MixtureSameFamily(mix, comp_p)

    comp_q = Independent(Normal(torch.stack([
        torch.full((dim,), mu1 - half_delta_mu),
        torch.full((dim,), mu1 + half_delta_mu),
    ], dim=0), torch.full((2, dim), sigma)), 1)
    q = MixtureSameFamily(mix, comp_q)

    qs = q.sample((n,))
    ps = p.sample((n,))
    mesh = torch.cat([qs, ps]).to(device)
    logr_true = (q.log_prob(mesh.cpu()) - p.log_prob(mesh.cpu())).squeeze().numpy()
    return mesh, logr_true


def evaluate(model, mesh, logr_true, rtol=1e-6, atol=1e-6, eps1=1e-5, eps2=1e-5):
    """Compute MSE between estimated and true log density ratios."""
    model.eval()
    with torch.no_grad():
        def ode_func(t, y, x_ref):
            t_tensor = torch.full((x_ref.size(0), 1), t, device=x_ref.device)
            rx = model(x_ref, t_tensor)
            return rx.detach().cpu().numpy().reshape(-1)

        p_get_rx = partial(ode_func, x_ref=mesh)
        sol = solve_ivp(p_get_rx, (eps1, 1.0 - eps2),
                        np.zeros(mesh.shape[0]),
                        method="RK45", rtol=rtol, atol=atol)
        est_logr = sol.y[:, -1]

    mse = np.mean(np.square(est_logr - logr_true))
    print(f"  true logr range: [{logr_true.min():.4f}, {logr_true.max():.4f}]")
    print(f"  est  logr range: [{est_logr.min():.4f}, {est_logr.max():.4f}]")
    print(f"  MSE: {mse:.6f}  (NFE: {sol.nfev})")
    return mse

def run_gmms(config, record_result_as_json=True):
    os.makedirs("model_chkpt", exist_ok=True)
    os.makedirs(f"model_chkpt/{config.experiment_type}", exist_ok=True)
    os.makedirs(f"model_chkpt/{config.experiment_type}/{config.loss_name}", exist_ok=True)
    
    os.makedirs("results", exist_ok=True)
    os.makedirs(f"results/{config.experiment_type}", exist_ok=True)
    os.makedirs(f"results/{config.experiment_type}/{config.loss_name}", exist_ok=True)
    
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device(config.device)
    timer = Timer()
    
    Dataset = get_dataset(config.dataset_name)(config.dim, config.k, device)
    ProbPath = get_path(config.prob_path_name)(config.dim, config.two_sb_var)
    Model = get_model(config.model_name)(config.dim, config.hidden_dim).to(device)
    optimizer = optim.Adam(Model.parameters(), lr=config.lr, betas=(0.9, 0.999), eps=1e-8)
    total_steps = config.n_iter + 1
    warmup_steps = max(1, total_steps // 10)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    
    loss_dict = {
        "ctsm": make_ctsm_sb_loss(ProbPath, config.factor, config.eps1, config.eps2, config.eps_factor, config.batch_size, device),
        "ctsmv": make_ctsmv_sb_loss(ProbPath, config.factor, config.eps1, config.eps2, config.eps_factor, config.batch_size, device),
        "dre_inf": make_tsm_sb_loss(ProbPath, config.factor, config.eps1, config.eps2, config.eps_factor, device, config.batch_size, Dataset.sample_sequence_on_the_fly_sb),
    }
    loss_fn = loss_dict[config.loss_name]
    
    loss_history = []
    mse_history = []
    
    val_mesh, val_logr_true = make_val_data(config.dim, config.k, device, n=config.n_eval_samples//2)
    
    # train
    timer.start()
    for step in range(config.n_iter + 1):
        Model.train()
        batch = Dataset.two_sample(config.batch_size)

        optimizer.zero_grad()
        loss = loss_fn(Model, batch)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % config.log_freq == 0:
            print(f"Step {step}/{config.n_iter}, Loss: {loss.item():.6f}")
            loss_history.append((step, loss.item()))

        if step % config.eval_freq == 0 and step > 0:
            timer.stop()
            print(f"\nEvaluate at Step={step}/{config.n_iter}")
            mse = evaluate(Model, val_mesh, val_logr_true,
                           rtol=config.rtol, atol=config.atol,
                           eps1=config.eps1, eps2=config.eps2)
            mse_history.append((step, mse))
            print("\n")
            timer.start()
    total_time = timer.elapsed()
    
    if record_result_as_json:
        result_path = f"results/{config.experiment_type}/{config.loss_name}/dim{config.dim}d.json"
        result_data = {
            "loss": loss_history,
            "mse": mse_history,
            "total_time": total_time,
        }
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2)

        chkpt_path = f"model_chkpt/{config.experiment_type}/{config.loss_name}/dim{config.dim}d.pt"
        torch.save(Model.state_dict(), chkpt_path)

        print(f"Saved results to {result_path}")
        print(f"Saved checkpoint to {chkpt_path}")
        
    else:
        return {
            "loss_history": loss_history,
            "mse_history": mse_history,
            "total_time": total_time,
            "model_state_dict": Model.state_dict(),
        }
