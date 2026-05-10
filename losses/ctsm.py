import torch

def make_ctsm_loss(prob_path, factor, eps1, eps2, eps_factor, batch_size, device):
    """Builds the CTSM loss with obj_var (implicit) weighting.

    The model predicts a scalar score; the target and scale are derived from
    the epsilon_target of the probability path.
    """
    def loss_fn(model, epsilon, qx, t, mean, std):
        # xt = epsilon * std + mean   reconstructs the path sample
        xt = epsilon * std + mean
        lambda_t, targets = prob_path.epsilon_target(epsilon, qx, t, factor)
        ctsm_loss = torch.square(targets - lambda_t * model(xt, t))
        return ctsm_loss

    def step_loss(model, samples):
        # samples = [qx]
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        mean, std, _var = prob_path.marginal_prob(*samples, t)
        epsilon = torch.randn(batch_size, prob_path.dim, device=device)
        return loss_fn(model, epsilon, *samples, t, mean, std).mean()

    return step_loss

def make_ctsm_sb_loss(prob_path, factor, eps1, eps2, eps_factor, batch_size, device):
    """Builds the CTSM loss (scalar epsilon prediction)."""
    def loss_fn(model, epsilon, px, qx, t, mean, std):
        xt = epsilon * std + mean
        lambda_t, targets = prob_path.epsilon_target(epsilon, px, qx, t, factor)
        ctsm_loss = torch.square(targets - lambda_t * model(xt, t))
        return ctsm_loss

    def step_loss(model, samples):
        # samples = [px, qx]
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        mean, std, _var = prob_path.marginal_prob(*samples, t)
        epsilon = torch.randn(batch_size, prob_path.dim, device=device)
        return loss_fn(model, epsilon, *samples, t, mean, std).mean()

    return step_loss

def make_ctsm_MI_loss(prob_path, factor, eps1, eps2, eps_factor, batch_size, device):
    """CTSM loss with obj_var weighting (embedded in epsilon_target).

    Matches the original get_toy_c_timewise_score_estimation logic with full=False.
    """

    def loss_fn(model, epsilon, qx, t, mean, std):
        xt = epsilon * std + mean
        lambda_t, targets = prob_path.epsilon_target(epsilon, qx, t, factor)
        ctsm_loss = torch.square(targets - lambda_t * model(xt, t))
        return ctsm_loss

    def step_loss(model, samples):
        # samples = qx  (from joint distribution)
        t = torch.rand(batch_size, 1, device=device) * eps_factor + eps1
        mean, std, _var = prob_path.marginal_prob(samples, t)
        epsilon = torch.randn((len(t), prob_path.dim), device=device)
        return loss_fn(model, epsilon, samples, t, mean, std).mean()

    return step_loss