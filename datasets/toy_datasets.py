import torch
from datasets import register
from torch.distributions import Normal, Independent, Categorical, MixtureSameFamily, MultivariateNormal, TransformedDistribution
import math
from torch.distributions.transforms import ReshapeTransform

@register("one_sided_gaussians")
class OneSidedGaussians:
    """One-sided setup: p = N(0, I), q = N(mu, I) with mu = 4."""

    def __init__(self, dim, device):
        self.dim = dim
        self.device = device
        number = 4.0
        self.q = Independent(
            Normal(torch.full((dim,), number, device=device),
                   torch.ones(dim, device=device)),
            reinterpreted_batch_ndims=1,
        )
        self.p = Independent(
            Normal(torch.zeros(dim, device=device),
                   torch.ones(dim, device=device)),
            reinterpreted_batch_ndims=1,
        )
        self.factor = 1.0  # unit_factor=True

    def two_sample(self, n):
        """Returns [qx, px] for the two-sided sampling scheme."""
        qx = self.q.sample((n,))
        px = self.p.sample((n,))
        return [qx.to(self.device), px.to(self.device)]
    
    def one_sample(self, n):
        """Returns [qx] for the one-sided sampling scheme."""
        qx = self.q.sample((n,))
        return [qx.to(self.device)]

    def sample_sequence_on_the_fly(self, qx, t):
        """Interpolates along OneVP: xt = t*qx + sqrt(1-t²)*epsilon."""
        px = torch.randn_like(qx)
        xt = torch.sqrt(1 - t ** 2) * px + t * qx
        return px, qx, xt

    def log_density_ratios(self, samples):
        return self.q.log_prob(samples) - self.p.log_prob(samples)
    
@register("two_sided_gmms")
class TwoSidedGMMs:
    """Two-sided setup: p and q are both mixtures of 2 Gaussians."""

    def __init__(self, dim, k, device):
        self.dim = dim
        self.device = device
        mix = Categorical(torch.full((2,), 0.5))
        sigma = math.sqrt(4.0 / (4.0 + k ** 2))
        half_delta_mu = 0.5 * k * sigma
        mu0 = 2.0
        mu1 = -2.0

        comp_p = Independent(
            Normal(torch.stack([
                torch.full((dim,), mu0 - half_delta_mu),
                torch.full((dim,), mu0 + half_delta_mu),
            ], dim=0),
                   torch.full((2, dim), sigma)),
            reinterpreted_batch_ndims=1,
        )
        self.p = MixtureSameFamily(mix, comp_p)

        comp_q = Independent(
            Normal(torch.stack([
                torch.full((dim,), mu1 - half_delta_mu),
                torch.full((dim,), mu1 + half_delta_mu),
            ], dim=0),
                   torch.full((2, dim), sigma)),
            reinterpreted_batch_ndims=1,
        )
        self.q = MixtureSameFamily(mix, comp_q)
        
        self.two_sb_var = 2.0
        self.factor = 1.0  # unit_factor=True

    def two_sample(self, n):
        qx = self.q.sample((n,))
        px = self.p.sample((n,))
        return [px.to(self.device), qx.to(self.device)]
    
    def log_density_ratios(self, samples):
        return self.q.log_prob(samples) - self.p.log_prob(samples)
    
    def sample_sequence_on_the_fly_sb(self, px, qx, t):
        """Schrödinger bridge interpolation with var=2.0 noise."""
        eps = torch.randn_like(px)
        xt = t * qx + (1 - t) * px + torch.sqrt(t * (1 - t) * self.two_sb_var) * eps
        return px, qx, xt

@register("MIs")
class GaussiansforMI:
    """Correlated Gaussian for mutual information estimation.

    q(x) = joint distribution with block-diagonal covariance (rho per pair)
    p(x) = N(0, I)  (product of marginals)

    The true MI is fixed per dimension, and rho is derived from it.
    """

    def __init__(self, dim, device):
        self.dim = dim
        self.device = device
        self.true_mutual_info = self._get_true_mi()
        self.rho = self._get_rho_from_mi(self.true_mutual_info, self.dim)
        self.factor = 1.0

        # Build block-diagonal covariance: each 2x2 block has corr rho
        cov_tensor = torch.tensor(
            [[[1.0, self.rho], [self.rho, 1.0]] for _ in range(self.dim // 2)],
            dtype=torch.float,
            device=self.device,
        )
        base_dist = Independent(
            MultivariateNormal(torch.zeros(dim // 2, 2, device=self.device), cov_tensor), 1
        )
        transform = ReshapeTransform((dim // 2, 2), (dim,))
        self.dist = TransformedDistribution(base_dist, [transform])

        self.denom_dist = Independent(
            Normal(torch.zeros(dim, device=self.device), torch.ones(dim, device=self.device)), 1
        )

    @staticmethod
    def _get_rho_from_mi(mi, n_dims):
        x = (4.0 * mi) / n_dims
        return math.sqrt(1.0 - math.exp(-x))

    def _get_true_mi(self):
        if self.dim == 20:
            return 5.0
        elif self.dim == 40:
            return 10.0
        elif self.dim == 80:
            return 20.0
        elif self.dim == 160:
            return 40.0
        elif self.dim == 320:
            return 80.0
        else:
            raise NotImplementedError(f"No true MI defined for dim={self.dim}")

    def sample_data_detach(self, n):
        return self.dist.sample((n,)).detach().to(self.device)

    def numerator_log_prob(self, u):
        return self.dist.log_prob(u)

    def denominator_log_prob(self, u):
        return self.denom_dist.log_prob(u)

    def empirical_mutual_info(self, samples):
        return (
            torch.mean(self.numerator_log_prob(samples) - self.denominator_log_prob(samples))
            .cpu()
            .detach()
            .numpy()
        )
