"""
VaDER (Variational Deep Embedding with Recurrence) in PyTorch.
Based on de Jong et al. 2019 (GigaScience) and VaDE (Jiang et al. 2017).
Reference implementation: https://github.com/johanndejong/VaDER (TensorFlow).

Data format
  X    : float array (N patients, T visits, D features); missing entries can be anything (NaN is fine)
  M    : 0/1 mask, same shape as X (1 = observed)
  sex  : optional (N,) array of 0/1, used only when cond=True (SexVaDER, a stretch goal)

Training happens in two phases, as in the original:
  1) pretrain as a plain autoencoder (reconstruction loss only)
  2) fit a diagonal Gaussian mixture on the latent means to initialise the prior, then train the full loss

Matched to the original code (and to Hahnel et al.'s settings via fit() defaults):
  - learned imputation values per (visit, feature), initialised at the observed means of the training data
  - Adam with gradient-norm clipping at 5.0
  - mixture-prior initialisation with GaussianMixture(reg_covar=1e-4) after a pretraining phase
  - no KL warm-up by default (warmup=0); 10 pretrain + 50 training epochs
  - early stopping on the relative change of the epoch loss (ratio 0.03 over a window of 8 epochs)
Intentional differences (listed in the proposal):
  - the latent code is fed to the decoder LSTM at every time step (original: as the LSTM initial state)
  - standard LSTM cells (original: peephole LSTM)
  - optional KL warm-up (original: none); off by default, enable with warmup=N epochs
  - missing-data re-weighting of the reconstruction loss is per patient (original: per batch)

PROGNOSIS WARNING: predict() reads the whole trajectory. Never use it to "predict" the future of a
patient whose later visits are inside X. Use a baseline-only classifier instead
(src/eval/baseline_prediction.py and src/eval/crossfit.py).
"""
import math
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture


def initial_imputation(X, M):
    """Observed mean per (visit, feature); falls back to the feature mean, then the overall mean."""
    X = np.asarray(X, dtype=float)
    Xo = np.where(np.asarray(M) > 0, np.nan_to_num(X), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_td = np.nanmean(Xo, axis=0)          # (T, D)
        per_d = np.nanmean(Xo, axis=(0, 1))      # (D,)
        overall = np.nanmean(Xo)
    overall = 0.0 if np.isnan(overall) else overall
    per_d = np.where(np.isnan(per_d), overall, per_d)
    return np.where(np.isnan(per_td), per_d[None, :], per_td).astype(np.float32)


class VaDER(nn.Module):
    def __init__(self, n_features, n_steps, n_clusters=2, latent_dim=2, hidden=32, cond=False,
                 impute_init=None):
        super().__init__()
        self.K, self.L, self.T, self.cond = n_clusters, latent_dim, n_steps, cond
        c = 1 if cond else 0
        init = torch.zeros(n_steps, n_features) if impute_init is None else torch.as_tensor(impute_init)
        # learned values used in place of missing entries ("implicit imputation"), one per (visit, feature)
        self.impute = nn.Parameter(init.clone().float())
        self.enc = nn.LSTM(n_features + c, hidden, batch_first=True)
        self.to_mu = nn.Linear(hidden, latent_dim)
        self.to_logvar = nn.Linear(hidden, latent_dim)
        self.dec = nn.LSTM(latent_dim + c, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)
        # Gaussian-mixture prior: one Gaussian per subtype
        self.pi_logits = nn.Parameter(torch.zeros(n_clusters))
        self.mu_c = nn.Parameter(torch.randn(n_clusters, latent_dim))
        self.logvar_c = nn.Parameter(torch.zeros(n_clusters, latent_dim))
        # residual SD per feature, set after training; used to add noise to synthetic patients
        self.register_buffer("resid_std", torch.ones(n_features))

    def _add_cond(self, seq, sex):
        if not self.cond:
            return seq
        s = sex.view(-1, 1, 1).expand(-1, seq.size(1), 1)
        return torch.cat([seq, s], dim=-1)

    def encode(self, x, m, sex=None):
        x = m * x + (1 - m) * self.impute          # fill missing entries with learned values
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
        # squared error summed over OBSERVED entries only, re-weighted so patients with many
        # missing values are not under-counted. Summing (not averaging) keeps the reconstruction
        # term on the same scale as the KL term, as in the original.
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


def _tensors(X, M, sex):
    X = torch.tensor(np.nan_to_num(np.asarray(X, dtype=float)), dtype=torch.float32)
    M = torch.tensor(np.asarray(M, dtype=float), dtype=torch.float32)
    S = torch.tensor(np.zeros(len(X)) if sex is None else np.asarray(sex, dtype=float), dtype=torch.float32)
    return X, M, S


def fit(X, M, sex=None, n_clusters=2, latent_dim=2, hidden=32, cond=False,
        pretrain_epochs=10, epochs=50, lr=1e-3, batch=64, seed=0, warmup=0,
        clip_norm=5.0, verbose=False, early_stopping=(0.03, 8), balance_sex=False):
    """Train VaDER on (X, M). All preprocessing must already be fit on these patients only.

    Defaults follow Hahnel et al. 2024 (10 pretrain epochs, 50 epochs, no KL warm-up).
    early_stopping=(ratio, window): after each phase-2 epoch compute r = |loss_e - loss_{e-1}| / loss_e;
    once `window` values of r exist, stop when their mean over the last `window` epochs is < ratio.
    None disables it. The returned model has `n_epochs_trained` (phase-2 epochs run) and
    `loss_history` (mean training loss per phase-2 epoch).

    balance_sex=True (needs `sex`, both sexes present): every epoch draws n patients WITH replacement,
    each woman with probability 1 / (2 n_women) and each man with 1 / (2 n_men), so the two sexes are
    equally represented in training on average (sex-balanced sampling; works with or without cond).
    The default (False) shuffles every patient once per epoch, exactly as before the option existed.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = VaDER(X.shape[2], X.shape[1], n_clusters, latent_dim, hidden, cond,
                  impute_init=initial_imputation(X, M))
    X, M, S = _tensors(X, M, sex)
    n = len(X)
    gen = torch.Generator().manual_seed(seed)
    weights = None
    if balance_sex:
        if sex is None:
            raise ValueError("balance_sex=True needs `sex`")
        s = np.asarray(sex, dtype=float)
        n_w, n_m = int((s == 1).sum()), int((s == 0).sum())
        if n_w == 0 or n_m == 0 or n_w + n_m != n:
            raise ValueError("balance_sex=True needs sex coded 0/1 with both sexes present")
        weights = torch.tensor(np.where(s == 1, 0.5 / n_w, 0.5 / n_m), dtype=torch.float64)

    def batches():
        if weights is None:
            idx = torch.randperm(n, generator=gen)
        else:
            idx = torch.multinomial(weights, n, replacement=True, generator=gen)
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            yield X[j], M[j], S[j]

    def step(opt, loss):
        opt.zero_grad()
        loss.backward()
        if clip_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        opt.step()

    # Phase 1: plain autoencoder (warm start)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(pretrain_epochs):
        for x, m, s in batches():
            mu, _ = model.encode(x, m, s)
            step(opt, model.recon_loss(model.decode(mu, x.size(1), s), x, m))

    # Initialise the mixture prior from a GMM fitted on the latent means
    with torch.no_grad():
        mu, _ = model.encode(X, M, S)
    if not torch.isfinite(mu).all():
        raise FloatingPointError("VaDER pretraining diverged (non-finite latent means); try a smaller lr")
    gmm = None
    for reg in (1e-4, 1e-3, 1e-2, 1e-1):          # 1e-4 as in the original; larger only if it fails
        try:
            gmm = GaussianMixture(n_clusters, covariance_type="diag", reg_covar=reg,
                                  random_state=seed).fit(mu.numpy().astype(np.float64))
            break
        except ValueError:
            continue
    if gmm is None:
        raise FloatingPointError("could not initialise the mixture prior (latent space collapsed)")
    with torch.no_grad():
        model.mu_c.copy_(torch.tensor(gmm.means_, dtype=torch.float32))
        model.logvar_c.copy_(torch.log(torch.tensor(gmm.covariances_, dtype=torch.float32)))
        model.pi_logits.copy_(torch.log(torch.tensor(gmm.weights_, dtype=torch.float32)))

    # Phase 2: full VaDER loss
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, rel = [], []
    for ep in range(epochs):
        # KL warm-up: weight rises from 0 to 1 over the first `warmup` epochs
        beta = min(1.0, (ep + 1) / warmup) if warmup else 1.0
        total = 0.0
        for x, m, s in batches():
            xhat, mu, logvar, z = model(x, m, s)
            loss = model.recon_loss(xhat, x, m) + beta * model.kl_loss(mu, logvar, z)
            step(opt, loss)
            total += loss.item() * len(x)
        history.append(total / n)
        if verbose and ep % 20 == 0:
            print(f"epoch {ep:3d}  loss {total / n:.3f}")
        if early_stopping is not None and len(history) > 1:
            ratio, window = early_stopping
            rel.append(abs(history[-1] - history[-2]) / max(abs(history[-1]), 1e-12))
            if len(rel) >= window and float(np.mean(rel[-window:])) < ratio:
                break
    model.n_epochs_trained = len(history)
    model.loss_history = history

    # residual SD per feature on observed entries (for noisy synthetic samples)
    with torch.no_grad():
        mu, _ = model.encode(X, M, S)
        resid = (model.decode(mu, X.size(1), S) - X) * M
        var = (resid ** 2).sum(dim=(0, 1)) / M.sum(dim=(0, 1)).clamp(min=1)
        model.resid_std.copy_(var.sqrt())
    return model


@torch.no_grad()
def loss(model, X, M, sex=None):
    """Mean loss on (X, M) using the posterior means (deterministic). Used for hyperparameter search."""
    X, M, S = _tensors(X, M, sex)
    mu, logvar = model.encode(X, M, S)
    rec = model.recon_loss(model.decode(mu, X.size(1), S), X, M).item()
    kl = model.kl_loss(mu, logvar, mu).item()
    return {"recon": rec, "kl": kl, "total": rec + kl}


@torch.no_grad()
def latent(model, X, M, sex=None):
    """Posterior means of z for each patient."""
    X, M, S = _tensors(X, M, sex)
    return model.encode(X, M, S)[0].numpy()


@torch.no_grad()
def predict(model, X, M, sex=None):
    """Subtype label and cluster probabilities for each patient (reads the WHOLE trajectory)."""
    X, M, S = _tensors(X, M, sex)
    mu, _ = model.encode(X, M, S)
    probs = model.responsibilities(mu).numpy()
    return probs.argmax(1), probs


@torch.no_grad()
def sample(model, cluster, n, T=None, sex_value=0.0, noise=True, seed=None):
    """Generate n synthetic trajectories from one subtype (the generative part).

    With noise=True, Gaussian observation noise with the per-feature residual SD is added, so
    synthetic patients are not unrealistically smooth. Mask out visits yourself if you want to
    mimic the missing-visit pattern of real patients.
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    T = T or model.T
    std = torch.exp(0.5 * model.logvar_c[cluster])
    z = model.mu_c[cluster] + torch.randn(n, model.L, generator=g) * std
    s = torch.full((n,), float(sex_value))
    x = model.decode(z, T, s)
    if noise:
        x = x + torch.randn(x.shape, generator=g) * model.resid_std
    return x.numpy()
