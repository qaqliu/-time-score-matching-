import torch
import math
from torch.distributions import Normal, Independent, Categorical, MixtureSameFamily
from prob_paths import register


@register("one_vp")
class OneVP:
    """One-sided variance-preserving probability path.

    xt = t * x1 + sqrt(1 - t²) * epsilon,  epsilon ~ N(0, I)
    t=0: pure noise N(0,I),  t=1: data x1.
    """

    def __init__(self, dim):
        self.dim = dim

    def marginal_prob(self, x1, t):
        mean = t * x1
        var = 1 - t ** 2
        std = torch.sqrt(var)
        return mean, std, var

    def epsilon_target(self, epsilon, x1, t, factor):
        """Conditional target for scalar epsilon matching (CTSM).

        Returns (lambda_t, target) where the loss is ||target - lambda_t * score||².
        """
        var = 1 - t ** 2
        std = torch.sqrt(var)
        temp = torch.sqrt(2 * t ** 2 + factor * var)  # var = 1 - t²
        return (
            var / temp,
            (self.dim * t
             - t * torch.sum(torch.square(epsilon), dim=-1, keepdim=True)
             + std * torch.sum(epsilon * x1, dim=-1, keepdim=True)
            ) / temp,
        )
        
    def full_epsilon_target(self, epsilon, x1, t, factor):
        """Conditional target for per-dimension epsilon matching (CTSM-v).

        Returns (lambda_t, targets) each broadcastable to (batch, dim).
        The loss is mean((targets - lambda_t * model_forward_full)²) over dims.
        """
        var = 1 - t ** 2
        std = torch.sqrt(var)
        temp = torch.sqrt(2 * t ** 2 + factor * var)  # var = 1 - t²
        return (
            var / temp,
            (t - t * torch.square(epsilon) + std * epsilon * x1) / temp,
        )
        
    def get_path_var_time_weighting_quantities(self, t0, t1, eps1, eps2, factor):
        def time_weighting_quantities(t):
            lambda_t = 1 - t ** 2
            lambda_t0 = 1 - t0 ** 2 + eps1 ** 2
            lambda_t1 = 1 - t1 ** 2 + eps2 ** 2
            lambda_dt = -2 * t
            return lambda_t, lambda_t0, lambda_t1, lambda_dt
        return time_weighting_quantities

@register("two_sb")
class TwoSB:
    """Two-sided Schrödinger bridge probability path.

    xt = (1-t)*x0 + t*x1 + sqrt(t*(1-t)*var) * epsilon,  epsilon ~ N(0, I)
    """

    def __init__(self, dim, var=2.0):
        self.dim = dim
        self.var = var
        self.sigma = math.sqrt(var)

    def marginal_prob(self, x0, x1, t):
        mean = (1 - t) * x0 + t * x1
        var = t * (1 - t) * self.var
        std = torch.sqrt(var)
        return mean, std, var
    
    def get_path_var_time_weighting_quantities(self, t0, t1, eps1, eps2, factor):
        """lambda(t) = gamma(t)² = t(1-t)*var."""
        def time_weighting_quantities(t):
            lambda_t = t * (1 - t) * self.var
            lambda_t0 = t0 * (1 - t0) * self.var + eps1 ** 2
            lambda_t1 = t1 * (1 - t1) * self.var + eps2 ** 2
            lambda_dt = (1 - 2 * t) * self.var
            return lambda_t, lambda_t0, lambda_t1, lambda_dt
        return time_weighting_quantities
    
    def epsilon_target(self, epsilon, x0, x1, t, factor):
        """Conditional target for scalar epsilon matching (CTSM).

        Returns (lambda_t, target) where loss = ||target - lambda_t * score||².
        """
        temp1 = torch.sqrt(1 - 4 * t + 4 * t ** 2
                           + 2 * factor * t - 2 * factor * t ** 2)
        lambda_t = math.sqrt(2) * t * (1 - t) / temp1
        temp2 = (1 - 2 * t) / temp1
        mut_d = x1 - x0
        return (
            lambda_t,
            (-1.0 / math.sqrt(2) * self.dim * temp2
             + temp2 / math.sqrt(2) * torch.sum(torch.square(epsilon), dim=-1,
                                                keepdim=True)
             + (math.sqrt(2) * torch.sqrt(t * (1 - t)) / temp1 / self.sigma
                * torch.sum(epsilon * mut_d, dim=-1, keepdim=True))),
        )
    
    def full_epsilon_target(self, epsilon, x0, x1, t, factor):
        """Conditional target for per-dimension epsilon matching (CTSM-v).

        Returns (lambda_t, targets) each broadcastable to (batch, dim).
        """
        temp1 = torch.sqrt(1 - 4 * t + 4 * t ** 2
                           + 2 * factor * t - 2 * factor * t ** 2)
        lambda_t = math.sqrt(2) * t * (1 - t) / temp1
        temp2 = (1 - 2 * t) / temp1
        mut_d = x1 - x0
        return (
            lambda_t,
            (-1.0 / math.sqrt(2) * temp2
             + temp2 / math.sqrt(2) * torch.square(epsilon)
             + math.sqrt(2) * torch.sqrt(t * (1 - t)) / temp1 / self.sigma
             * epsilon * mut_d),
        )