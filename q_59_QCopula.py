"""
QCopula - Quantum Copula Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from scipy.stats import norm
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
PCA_DIM = 5
EPS = 1e-8


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def compute_quantum_kernel():
    n_states = 1 << NUM_QUBITS
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)

    statevectors = []
    for v in range(n_states):
        feat = value_to_features(v)
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        statevectors.append(sv)

    K = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(i, n_states):
            fid = abs(statevectors[i].inner(statevectors[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def to_normal_scores(x):
    n = len(x)
    r = np.argsort(np.argsort(x)) + 1
    u = (r - 0.5) / (n + EPS)
    u = np.clip(u, EPS, 1 - EPS)
    return norm.ppf(u)


def kernel_pca_coords(K, dim=PCA_DIM):
    n = K.shape[0]
    one_n = np.ones((n, n)) / n
    K_c = K - one_n @ K - K @ one_n + one_n @ K @ one_n
    vals, vecs = np.linalg.eigh(K_c)
    idx = np.argsort(vals)[::-1][:dim]
    coords = vecs[:, idx] * np.sqrt(np.maximum(vals[idx], 0))
    return coords


def gaussian_copula_regression(X, y):
    n = X.shape[0]
    z_x = np.column_stack([to_normal_scores(X[:, k]) for k in range(X.shape[1])])
    z_y = to_normal_scores(y)
    z_x = np.clip(z_x, -6, 6)
    z_y = np.clip(z_y, -6, 6)

    Z = np.column_stack([z_x, z_y])
    mu = Z.mean(axis=0)
    Sigma = np.cov(Z.T)
    Sigma = Sigma + 1e-6 * np.eye(Sigma.shape[0])

    d_x = X.shape[1]
    Sigma_xx = Sigma[:d_x, :d_x]
    Sigma_yx = Sigma[d_x:, :d_x]
    mu_x, mu_y = mu[:d_x], mu[d_x]

    Sigma_xx_inv = np.linalg.inv(Sigma_xx)
    z_pred = mu_y + Sigma_yx @ Sigma_xx_inv @ (z_x - mu_x).T
    z_pred = z_pred.flatten()
    z_pred = np.clip(z_pred, -6, 6)

    u_pred = norm.cdf(z_pred)
    u_pred = np.clip(u_pred, EPS, 1 - EPS)
    x_sorted = np.sort(y)
    p_cdf = (np.arange(n) + 0.5) / n
    pred = np.interp(u_pred, p_cdf, x_sorted)
    return pred


def quantum_copula_regression(K, y):
    coords = kernel_pca_coords(K)
    pred = gaussian_copula_regression(coords, y)
    pred = np.maximum(pred, 0)
    if pred.sum() > 0:
        pred /= pred.sum()
    return pred


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    print(f"\n--- Kvantni kernel (ZZFeatureMap, {NUM_QUBITS}q, reps=1) ---")
    K = compute_quantum_kernel()
    print(f"  Kernel matrica: {K.shape}, rang: {np.linalg.matrix_rank(K)}")

    print(f"\n--- QCopula: Gaussian copula, Kernel PCA {PCA_DIM}D ---")
    dists = []
    for pos in range(7):
        y = build_empirical(draws, pos)
        pred = quantum_copula_regression(K, y)

        dists.append(pred)

        mse = np.mean((pred - y) ** 2)
        top_idx = np.argsort(pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{pred[i]:.3f}" for i in top_idx)
        print(f"  Poz {pos+1}: MSE={mse:.6f}  {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QCopula, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()



"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel (ZZFeatureMap, 5q, reps=1) ---
  Kernel matrica: (32, 32), rang: 32

--- QCopula: Gaussian copula, Kernel PCA 5D ---
  Poz 1: MSE=0.002017  1:0.189 | 5:0.141 | 15:0.110
  Poz 2: MSE=0.000764  6:0.087 | 2:0.081 | 8:0.080
  Poz 3: MSE=0.000326  13:0.057 | 3:0.055 | 9:0.055
  Poz 4: MSE=0.000284  17:0.062 | 23:0.056 | 27:0.053
  Poz 5: MSE=0.000398  18:0.063 | 24:0.063 | 28:0.057
  Poz 6: MSE=0.000732  25:0.072 | 35:0.070 | 32:0.059
  Poz 7: MSE=0.002511  18:0.098 | 38:0.085 | 36:0.085

==================================================
Predikcija (QCopula, deterministicki, seed=39):
[1, 6, 13, 17, 18, 25, 38]
==================================================
"""



"""
QCopula - Quantum Copula Regression

Isti kvantni kernel (ZZFeatureMap, 5 qubita)
Kernel PCA u 5 dimenzija
Gaussian copula: transformacija u normalne skorove, zajednička kovarijansa, uslovna sredina
Predikcija: E[z_y | z_x] → Φ⁻¹ → inverz empirijske CDF od y
Modelira zavisnost između kernel prostora i cilja
Različit od ostalih modela
Deterministički, brz
"""
