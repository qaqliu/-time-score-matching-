import torch
import torch.autograd as autograd

def make_tsm_loss(prob_path, factor, eps1, eps2, eps_factor, device, batch_size,
                  interpolate_fn):
    """Builds the TSM loss with path_var weighting."""
    t0 = torch.zeros(batch_size, 1, device=device) + eps1
    t1 = torch.ones(batch_size, 1, device=device) - eps2

    twq = prob_path.get_path_var_time_weighting_quantities(
        t0, t1, eps1, eps2, factor)

    def loss_fn(model, samples):
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        px, qx, xt = interpolate_fn(*samples, t)

        lambda_t, lambda_t0, lambda_t1, lambda_dt = twq(t=t)

        term1 = 2 * model(px, t0) * lambda_t0
        term2 = 2 * model(qx, t1) * lambda_t1

        t.requires_grad_(True)
        xt_score = model(xt, t)
        xt_score_dt = autograd.grad(xt_score.sum(), t, create_graph=True)[0]
        term3 = 2 * xt_score_dt * lambda_t
        term4 = 2 * xt_score * lambda_dt
        term5 = xt_score ** 2 * lambda_t

        loss = term1 - term2 + term3 + term4 + term5
        return loss.mean()

    return loss_fn

def make_tsm_sb_loss(prob_path, factor, eps1, eps2, eps_factor, device, batch_size,
                  interpolate_fn):
    """Builds the TSM loss with path_var weighting."""
    t0 = torch.zeros(batch_size, 1, device=device) + eps1
    t1 = torch.ones(batch_size, 1, device=device) - eps2

    twq = prob_path.get_path_var_time_weighting_quantities(
        t0, t1, eps1, eps2, factor)

    def loss_fn(model, samples):
        # samples = [px, qx] from two_sample
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1

        px, qx, xt = interpolate_fn(*samples, t)

        lambda_t, lambda_t0, lambda_t1, lambda_dt = twq(t=t)

        term1 = 2 * model(px, t0) * lambda_t0
        term2 = 2 * model(qx, t1) * lambda_t1

        t.requires_grad_(True)
        xt_score = model(xt, t)
        xt_score_dt = autograd.grad(xt_score.sum(), t, create_graph=True)[0]
        term3 = 2 * xt_score_dt * lambda_t
        term4 = 2 * xt_score * lambda_dt
        term5 = xt_score ** 2 * lambda_t

        loss = term1 - term2 + term3 + term4 + term5
        return loss.mean()

    return loss_fn

def make_tsm_MI_loss(dim, eps1, eps2, eps_factor, batch_size, device):
    """TSM loss with OneVP path_var weighting.

    Matches the original get_toy_timewise_score_estimation logic.
    """
    t0 = torch.zeros(batch_size, 1, device=device) + eps1
    t1 = torch.ones(batch_size, 1, device=device) - eps2

    def _time_weighting(t):
        """OneVP path_var weighting (from ToyInterpXt.get_path_var_time_weighting_quantities)."""
        lambda_t = 1.0 - t ** 2
        lambda_t0 = 1.0 - t0 ** 2 + eps1 ** 2
        lambda_t1 = 1.0 - t1 ** 2 + eps2 ** 2
        lambda_dt = -2.0 * t
        return lambda_t, lambda_t0, lambda_t1, lambda_dt

    def step_loss(model, samples):
        # samples = qx  (from joint distribution)
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        px = torch.randn_like(samples)

        # OneVP interpolation: xt = t * qx + sqrt(1 - t²) * px
        mean = t * samples
        var = 1.0 - t ** 2
        std = torch.sqrt(var)
        xt = mean + px * std

        lambda_t, lambda_t0, lambda_t1, lambda_dt = _time_weighting(t)

        # Boundary terms (model returns scalar time score)
        term1 = 2.0 * model(px, t0) * lambda_t0
        term2 = 2.0 * model(samples, t1) * lambda_t1

        # Time-derivative term: only direct ∂s/∂t (not through xt).
        # xt was constructed before t.requires_grad_(True), so there is no
        # gradient path from t to xt — autograd.grad only captures ∂s/∂t.
        t.requires_grad_(True)
        xt_score = model(xt, t)
        xt_score_dt = autograd.grad(xt_score.sum(), t, create_graph=True)[0]

        term3 = 2.0 * xt_score_dt * lambda_t
        term4 = 2.0 * xt_score * lambda_dt
        term5 = xt_score ** 2 * lambda_t

        loss = term1 - term2 + term3 + term4 + term5
        return loss.mean()

    return step_loss