"""
Minimal VaDER (Variational Deep Embedding with Recurrence) in PyTorch.
Based on de Jong et al. 2019 (GigaScience) and VaDE (Jiang et al. 2017).

Data format
  X    : float array (N patients, T visits, D features), missing entries can be anything (e.g. 0)
  M    : 0/1 mask, same shape as X (1 = observed)
  sex  : optional (N,) array of 0/1, used only when cond=True (sex-conditioned VaDER)

Training happens in two phases:
  1) pretrain as a plain autoencoder (reconstruction loss only)
  2) fit a Gaussian mixture on the latent means to initialise the prior, then train the full VaDER loss
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture


class VaDER(nn.Module):
    def __init__(self, n_features, n_clusters=2, latent_dim=2, hidden=32, cond=False):
        super().__init__()
        self.K, self.L, self.cond = n_clusters, latent_dim, cond
        c = 1 if cond else 0
        # learned values used in place of missing entries ("implicit imputation")
        self.impute = nn.Parameter(torch.zeros(n_features))
        self.enc = nn.LSTM(n_features + c, hidden, batch_first=True)
        self.to_mu = nn.Linear(hidden, latent_dim)
        self.to_logvar = nn.Linear(hidden, latent_dim)
        self.dec = nn.LSTM(latent_dim + c, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)
        # Gaussian-mixture prior: one Gaussian per subtype
        self.pi_logits = nn.Parameter(torch.zeros(n_clusters))
        self.mu_c = nn.Parameter(torch.randn(n_clusters, latent_dim))
        self.logvar_c = nn.Parameter(torch.zeros(n_clusters, latent_dim))

    def _add_cond(self, seq, sex):
        if not self.cond:
            return seq
        s = sex.view(-1, 1, 1).expand(-1, seq.size(1), 1)
        return torch.cat([seq, s], dim=-1)

    def encode(self, x, m, sex=None):
        x = m * x + (1 - m) * self.impute          # fill missing with learned values
        _, (h, _) = self.enc(self._add_cond(x, sex))
        h = h[-1]
        return self.to_mu(h), self.to_logvar(h)

    def decode(self, z, T, sex=None):
        zseq = z.unsqueeze(1).expand(-1, T, -1)    # feed z at every time step
        hs, _ = self.dec(self._add_cond(zseq, sex))
        return self.out(hs)

    def forward(self, x, m, sex=None):
        mu, logvar = self.encode(x, m, sex)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)   # reparameterisation trick
        return self.decode(z, x.size(1), sex), mu, logvar, z

    # ---- losses -------------------------------------------------------
    @staticmethod
    def recon_loss(xhat, x, m):
        # squared error summed over OBSERVED entries only, re-weighted so patients with
        # many missing values are not under-counted. Summing (not averaging) keeps the
        # reconstruction term on the same scale as the KL term; averaging makes the KL
        # dominate and all patients collapse into one cluster.
        se = ((xhat - x) ** 2) * m
        n_entries = x.size(1) * x.size(2)
        return (se.sum(dim=(1, 2)) * n_entries / m.sum(dim=(1, 2)).clamp(min=1)).mean()

    def log_p_z_given_c(self, z):
        # log N(z | mu_c, var_c) for every cluster c -> shape (N, K)
        z = z.unsqueeze(1)
        var = torch.exp(self.logvar_c)
        return -0.5 * (self.logvar_c + (z - self.mu_c) ** 2 / var + math.log(2 * math.pi)).sum(-1)

    def responsibilities(self, z):
        # p(cluster | z): how strongly each patient belongs to each subtype
        log_pi = F.log_softmax(self.pi_logits, dim=0)
        return F.softmax(log_pi + self.log_p_z_given_c(z), dim=1)

    def kl_loss(self, mu, logvar, z):
        # KL between q(z,c|x) and the Gaussian-mixture prior p(z,c) (VaDE ELBO terms)
        gamma = self.responsibilities(z)                      # (N, K)
        log_pi = F.log_softmax(self.pi_logits, dim=0)
        var_c = torch.exp(self.logvar_c)                      # (K, L)
        mu, logvar = mu.unsqueeze(1), logvar.unsqueeze(1)     # (N, 1, L)
        t1 = 0.5 * (gamma * (self.logvar_c + torch.exp(logvar) / var_c
                             + (mu - self.mu_c) ** 2 / var_c).sum(-1)).sum(1)
        t2 = (gamma * (torch.log(gamma + 1e-10) - log_pi)).sum(1)
        t3 = -0.5 * (1 + logvar.squeeze(1)).sum(1)
        return (t1 + t2 + t3).mean()


def fit(X, M, sex=None, n_clusters=2, latent_dim=2, hidden=32, cond=False,
        pretrain_epochs=50, epochs=100, lr=1e-3, batch=64, seed=0, warmup=30, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.tensor(np.nan_to_num(X), dtype=torch.float32)
    M = torch.tensor(M, dtype=torch.float32)
    S = torch.tensor(sex if sex is not None else np.zeros(len(X)), dtype=torch.float32)
    model = VaDER(X.shape[2], n_clusters, latent_dim, hidden, cond)
    n = len(X)

    def batches():
        idx = torch.randperm(n)
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            yield X[j], M[j], S[j]

    # Phase 1: plain autoencoder (warm start)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(pretrain_epochs):
        for x, m, s in batches():
            mu, _ = model.encode(x, m, s)
            loss = model.recon_loss(model.decode(mu, x.size(1), s), x, m)
            opt.zero_grad(); loss.backward(); opt.step()

    # Initialise the mixture prior from a GMM fitted on the latent means
    with torch.no_grad():
        mu, _ = model.encode(X, M, S)
    gmm = GaussianMixture(n_clusters, covariance_type='diag', random_state=seed).fit(mu.numpy())
    with torch.no_grad():
        model.mu_c.copy_(torch.tensor(gmm.means_, dtype=torch.float32))
        model.logvar_c.copy_(torch.log(torch.tensor(gmm.covariances_, dtype=torch.float32)))
        model.pi_logits.copy_(torch.log(torch.tensor(gmm.weights_, dtype=torch.float32)))

    # Phase 2: full VaDER loss
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        # KL warm-up: weight rises from 0 to 1 over the first `warmup` epochs,
        # which stops the mixture prior from collapsing all patients into one cluster
        beta = min(1.0, (ep + 1) / warmup) if warmup else 1.0
        total = 0.0
        for x, m, s in batches():
            xhat, mu, logvar, z = model(x, m, s)
            loss = model.recon_loss(xhat, x, m) + beta * model.kl_loss(mu, logvar, z)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(x)
        if verbose and ep % 20 == 0:
            print(f"epoch {ep:3d}  loss {total / n:.3f}")
    return model


@torch.no_grad()
def predict(model, X, M, sex=None):
    """Return the subtype label and the cluster probabilities for each patient."""
    X = torch.tensor(np.nan_to_num(X), dtype=torch.float32)
    M = torch.tensor(M, dtype=torch.float32)
    S = torch.tensor(sex if sex is not None else np.zeros(len(X)), dtype=torch.float32)
    mu, _ = model.encode(X, M, S)
    probs = model.responsibilities(mu).numpy()
    return probs.argmax(1), probs


@torch.no_grad()
def sample(model, cluster, n, T, sex_value=0.0):
    """Generate n synthetic trajectories from one subtype (the generative part)."""
    std = torch.exp(0.5 * model.logvar_c[cluster])
    z = model.mu_c[cluster] + torch.randn(n, model.L) * std
    s = torch.full((n,), float(sex_value))
    return model.decode(z, T, s).numpy()
