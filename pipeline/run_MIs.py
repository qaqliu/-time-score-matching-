import numpy as np
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.autograd as autograd
from torch.distributions import Normal, Independent
from transformers import get_cosine_schedule_with_warmup
from scipy.integrate import solve_ivp
from functools import partial
import matplotlib.pyplot as plt
from datasets import get_dataset
from prob_paths import get_path
from models import get_model
from losses import make_ctsm_MI_loss, make_ctsmv_MI_loss, make_tsm_MI_loss
from utils import Timer
import os

def evaluate(model, dataset, rtol=1e-6, atol=1e-6, eps1=0.0, eps2=1e-5):
    """Estimate MI via ODE integration and compare to true MI.

    Uses forward() which returns a scalar time score (summed over dims).
    """
    model.eval()
    with torch.no_grad():
        eval_samples = dataset.sample_data_detach(10000)
        emp_mi = dataset.empirical_mutual_info(eval_samples)
        true_mi = dataset.true_mutual_info

        def ode_func(t, y, x_ref):
            t_tensor = torch.full((x_ref.size(0), 1), t, device=x_ref.device)
            rx = model(x_ref, t_tensor)  # forward() returns scalar
            return rx.detach().cpu().numpy().reshape(-1)

        p_get_rx = partial(ode_func, x_ref=eval_samples)
        sol = solve_ivp(
            p_get_rx, (eps1, 1.0 - eps2),
            np.zeros(eval_samples.shape[0]),
            method="RK45", rtol=rtol, atol=atol,
        )
        est_logr = sol.y[:, -1]
        est_mi = np.mean(est_logr)
        mse = np.square(true_mi - est_mi)

    print(f"  true MI: {true_mi:.6f}")
    print(f"  empirical MI: {emp_mi:.6f}")
    print(f"  est MI: {est_mi:.6f}")
    print(f"  MSE (vs true MI): {mse:.6f}  (NFE: {sol.nfev})")
    return mse, est_mi

def run_MIs(config, record_result_as_json=True):
    os.makedirs("model_chkpt", exist_ok=True)
    os.makedirs(f"model_chkpt/{config.experiment_type}", exist_ok=True)
    os.makedirs(f"model_chkpt/{config.experiment_type}/{config.loss_name}", exist_ok=True)
    
    os.makedirs("results", exist_ok=True)
    os.makedirs(f"results/{config.experiment_type}", exist_ok=True)
    os.makedirs(f"results/{config.experiment_type}/{config.loss_name}", exist_ok=True)
    
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device(config.device)
    timer = Timer()
    
    Dataset = get_dataset(config.dataset_name)(config.dim, device)
    ProbPath = get_path(config.prob_path_name)(config.dim)
    Model = get_model(config.model_name)(config.dim).to(device)
    optimizer = optim.Adam(Model.parameters(), lr=config.lr, betas=(0.9, 0.999), eps=1e-8)
    total_steps = config.n_iter + 1
    warmup_steps = max(1, total_steps // 10)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    
    loss_dict = {
        "ctsm": make_ctsm_MI_loss(ProbPath, config.factor, config.eps1, config.eps2, config.eps_factor, config.batch_size, device),
        "ctsmv": make_ctsmv_MI_loss(ProbPath, config.factor, config.eps1, config.eps2, config.eps_factor, config.batch_size, device),
        "dre_inf": make_tsm_MI_loss(config.dim, config.eps1, config.eps2, config.eps_factor, config.batch_size, device),
    }
    loss_fn = loss_dict[config.loss_name]
    
    loss_history = []
    mse_history = []
    mi_history = []
    
    timer.start()
    for step in range(config.n_iter + 1):
        Model.train()
        batch = Dataset.sample_data_detach(config.batch_size)
        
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
            mse, est_mi = evaluate(Model, Dataset, rtol=config.rtol, atol=config.atol, eps1=config.eps1, eps2=config.eps2)
            mse_history.append((step, mse))
            mi_history.append((step, est_mi))
            print("\n")
            timer.start()
    total_time = timer.elapsed()
    
    if record_result_as_json:
        result_path = f"results/{config.experiment_type}/{config.loss_name}/dim{config.dim}d.json"
        result_data = {
            "loss": loss_history,
            "mse": mse_history,
            "estimated_mi": mi_history,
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
            "estimated_mi_history": mi_history,
            "total_time": total_time,
            "model_state_dict": Model.state_dict(),
        }