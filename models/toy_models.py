import torch
import torch.nn as nn
from models import register

@register("toy_time_score_net")
class TimeScoreNet(nn.Module):
    """MLP that takes (x, t) and outputs a scalar time score."""

    def __init__(self, dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, t):
        xt = torch.cat([x, t], dim=-1)
        return self.net(xt)
    
@register("toy_full_time_score_net")
class FullTimeScoreNet(nn.Module):
    """MLP that outputs a per-dimension score.

    forward_full(x, t) → (batch, dim)
    forward(x, t)       → (batch,)     summed over dims (used for ODE evaluation)
    """

    def __init__(self, dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward_full(self, x, t):
        xt = torch.cat([x, t], dim=-1)
        return self.net(xt)

    def forward(self, x, t):
        return torch.sum(self.forward_full(x, t), dim=-1)
    
@register("toy_MI_net")
class MVNParamScoreNetwork(nn.Module):
    """Parametric score network that learns a dxd matrix theta.

    Computes the time score analytically via matrix operations.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.theta = nn.Parameter(torch.randn(dim, dim).normal_(0, 0.05))

    def forward(self, x, t):
        id_mat = torch.eye(self.dim).to(x.device).view(1, 1, self.dim, self.dim)
        t = t.view(-1, 1, 1, 1)
        theta_mat = self.theta.view(1, 1, self.dim, self.dim)

        new_cov = id_mat + (t ** 2 * theta_mat)
        new_cov_inv = torch.inverse(new_cov)

        term1 = t[:, :, 0, 0] * torch.einsum(
            "bii->b", (theta_mat @ new_cov_inv).squeeze()
        ).unsqueeze(1)
        term2 = (
            t
            * (
                x.view(-1, 1, 1, self.dim)
                @ new_cov_inv
                @ theta_mat
                @ new_cov_inv
                @ x.view(-1, 1, 1, self.dim).permute(0, 1, 3, 2)
            )
        )[:, :, 0, 0]
        out_t = -term1 + term2
        return out_t
    
@register("toy_MI_net_full")
class FullMVNParamScoreNetwork(nn.Module):
    """Parametric score network that learns a dxd matrix theta.

    forward_full(x, t) → (batch, dim)   per-dimension score (for CTSM-v loss)
    forward(x, t)       → (batch, 1)    summed over dims (for ODE evaluation)
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.theta = nn.Parameter(torch.randn(dim, dim).normal_(0, 0.05))

    def forward(self, x, t):
        """Scalar time score — used for ODE integration."""
        id_mat = torch.eye(self.dim).to(x.device).view(1, 1, self.dim, self.dim)
        t_ = t.view(-1, 1, 1, 1)
        theta_mat = self.theta.view(1, 1, self.dim, self.dim)

        new_cov = id_mat + (t_ ** 2 * theta_mat)
        new_cov_inv = torch.inverse(new_cov)

        term1 = t_[:, :, 0, 0] * torch.einsum(
            "bii->b", (theta_mat @ new_cov_inv).squeeze()
        ).unsqueeze(1)
        term2 = (
            t_
            * (
                x.view(-1, 1, 1, self.dim)
                @ new_cov_inv
                @ theta_mat
                @ new_cov_inv
                @ x.view(-1, 1, 1, self.dim).permute(0, 1, 3, 2)
            )
        )[:, :, 0, 0]
        out_t = -term1 + term2
        return out_t

    def forward_full(self, x, t):
        """Per-dimension time score — used for CTSM-v loss."""
        id_mat = torch.eye(self.dim).to(x.device).view(1, 1, self.dim, self.dim)
        t_ = t.view(-1, 1, 1, 1)
        theta_mat = self.theta.view(1, 1, self.dim, self.dim)

        new_cov = id_mat + (t_ ** 2 * theta_mat)
        new_cov_inv = torch.inverse(new_cov)

        temp = 1.0 - t_ ** 2
        post_cov = temp * new_cov_inv @ (theta_mat + id_mat)
        post_mean = (t_ / temp).squeeze(-1) * torch.einsum("nijk,nk->nij", post_cov, x)
        x_ = x[:, None]

        t_sq = t_.squeeze(-1)
        temp_sq = temp.squeeze(-1)

        out_t = (
            t_sq * temp_sq
            - t_sq * (torch.square(post_mean) + torch.diagonal(post_cov, dim1=-2, dim2=-1))
            - t_sq * torch.square(x_)
            + (t_sq ** 2 + 1.0) * x_ * post_mean
        ) / temp_sq ** 2

        return out_t.squeeze()