"""
Test VaDER on FAKE data shaped like PPMI (no real patient data needed).
Two hidden subtypes: slow and fast progressors. 20% of entries are missing.
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score
from vader import fit, predict, sample

rng = np.random.default_rng(0)
N, T, D = 400, 5, 4                       # patients, yearly visits, scores
true = (rng.random(N) < 0.25).astype(int) # 25% fast progressors
sex = (rng.random(N) < 0.35).astype(float)  # ~35% women, like PPMI

slope = np.where(true == 1, 1.0, 0.25)    # fast vs slow decline per year
t = np.arange(T)
X = np.zeros((N, T, D))
for d in range(D):
    X[:, :, d] = rng.normal(0, 0.5, (N, 1)) + slope[:, None] * t + rng.normal(0, 0.3, (N, T))
X = (X - X.mean((0, 1))) / X.std((0, 1))  # standardise each score

M = (rng.random((N, T, D)) > 0.2).astype(float)   # 1 = observed
X[M == 0] = np.nan                                # simulate missing visits

for cond in (False, True):
    model = fit(X, M, sex=sex, n_clusters=2, cond=cond, seed=0)
    labels, probs = predict(model, X, M, sex=sex)
    name = "sex-conditioned VaDER" if cond else "plain VaDER"
    print(f"{name:22s} ARI vs true subtypes: {adjusted_rand_score(true, labels):.2f}  "
          f"cluster sizes: {np.bincount(labels)}")

synth = sample(model, cluster=0, n=5, T=T)
print("synthetic trajectories shape:", synth.shape)
