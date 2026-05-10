import torch

def make_ctsmv_loss(prob_path, factor, eps1, eps2, eps_factor, batch_size, device):
    """Builds the CTSM-v loss (full epsilon prediction).

    The model's forward_full predicts a per-dimension vector; the target
    is a per-dimension vector derived from full_epsilon_target.
    The loss averages MSE over dimensions then over the batch.
    """
    def loss_fn(model, epsilon, qx, t, mean, std):
        xt = epsilon * std + mean
        lambda_t, targets = prob_path.full_epsilon_target(epsilon, qx, t, factor)
        # forward_full → (batch, dim), targets → (batch, dim), lambda_t → (batch, 1)
        ctsm_loss = torch.mean(
            torch.square(targets - lambda_t * model.forward_full(xt, t)),
            dim=-1,
        )
        return ctsm_loss

    def step_loss(model, samples):
        # samples = [qx]
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        mean, std, _var = prob_path.marginal_prob(*samples, t)
        epsilon = torch.randn(batch_size, prob_path.dim, device=device)
        return loss_fn(model, epsilon, *samples, t, mean, std).mean()

    return step_loss

def make_ctsmv_sb_loss(prob_path, factor, eps1, eps2, eps_factor, batch_size, device):
    """Builds the CTSM-v loss (full epsilon prediction)."""
    def loss_fn(model, epsilon, px, qx, t, mean, std):
        xt = epsilon * std + mean
        lambda_t, targets = prob_path.full_epsilon_target(epsilon, px, qx, t, factor)
        ctsm_loss = torch.mean(
            torch.square(targets - lambda_t * model.forward_full(xt, t)),
            dim=-1,
        )
        return ctsm_loss

    def step_loss(model, samples):
        # samples = [px, qx]
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        mean, std, _var = prob_path.marginal_prob(*samples, t)
        epsilon = torch.randn(batch_size, prob_path.dim, device=device)
        return loss_fn(model, epsilon, *samples, t, mean, std).mean()

    return step_loss

def make_ctsmv_MI_loss(prob_path, factor, eps1, eps2, eps_factor, batch_size, device):
    """CTSM-v loss with obj_var weighting (embedded in full_epsilon_target).

    Matches the original get_toy_c_timewise_score_estimation logic with full=True.
    The model's forward_full predicts a per-dimension vector; the target is also
    per-dimension.  The loss averages MSE over dimensions then over the batch.
    """

    def loss_fn(model, epsilon, qx, t, mean, std):
        xt = epsilon * std + mean
        lambda_t, targets = prob_path.full_epsilon_target(epsilon, qx, t, factor)
        ctsm_loss = torch.mean(
            torch.square(targets - lambda_t * model.forward_full(xt, t)),
            dim=-1,
        )
        return ctsm_loss

    def step_loss(model, samples):
        # samples = qx  (from joint distribution)
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        mean, std, _var = prob_path.marginal_prob(samples, t)
        epsilon = torch.randn((len(t), prob_path.dim), device=device)
        return loss_fn(model, epsilon, samples, t, mean, std).mean()

    return step_loss