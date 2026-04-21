#!/usr/bin/env python3
"""
Q9 Transfer Learning — tehnika: PQC → PQC parameter transfer
(čisto kvantno, bez klasičnog optimizera i bez hibrida).

Arhitektura:
  - Source PQC (nq qubit-a, L_src slojeva):
      · u svakom sloju l = 0..L_src-1:  Ry(θ_{l,k}) na svakom qubit-u k,
        zatim ring-CNOT entanglement (k→k+1, poslednji→0).
      · Parametri θ* = θ_{l,k} su DETERMINISTIČKI izvedeni iz freq_vector-a
        CELOG CSV-a (f_norm · π · N_MAX), uz deterministički raspored indeksa.
  - Transfer: θ* se preuzimaju kao „pretrained weights“ i primenjuju u
    target PQC istom strukturom (source deo „frozen“).
  - Target PQC = source + L_tgt HEAD slojeva Ry sa uglom
        θ_head_{l,k} = head_scale · θ*_{L_src-1, k} · (1 + 0.1·l)
    i linear-CNOT entanglement (k→k+1).
  - Iz egzaktnog Statevector-a target PQC-a uzima se raspodela |ψ|^2
    nad 2^nq stanja → bias_39 (mod-39 preslikavanje) → NEXT (TOP-7).

Sve deterministički: seed=39; parametri i marked iz CELOG CSV-a.
Deterministička grid-optimizacija (nq, L_src, L_tgt, head_scale)
po meri cos(bias_39, freq_csv).

Okruženje: Python 3.11.13, qiskit 1.4.4, qiskit-machine-learning 0.8.3, macOS M1 (vidi README.md).
"""

from __future__ import annotations

import csv
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass

# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4600_k31.csv")
N_NUMBERS = 7
N_MAX = 39

GRID_NQ = (5, 6)
GRID_L_SRC = (3, 4, 5)
GRID_L_TGT = (1, 2)
GRID_HEAD_SCALE = (0.25, 0.5, 1.0)


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def freq_vector(H: np.ndarray) -> np.ndarray:
    c = np.zeros(N_MAX, dtype=np.float64)
    for v in H.ravel():
        if 1 <= v <= N_MAX:
            c[int(v) - 1] += 1.0
    return c


# =========================
# Source PQC — parametri θ* iz CELOG CSV-a (deterministički)
# =========================
def source_params(H: np.ndarray, nq: int, L: int) -> np.ndarray:
    """θ*_{l,k} = π · N_MAX · f_norm[(k + l·nq) mod N_MAX]."""
    f = freq_vector(H)
    s = float(f.sum())
    fn = f / s if s > 0 else np.ones(N_MAX, dtype=np.float64) / N_MAX
    theta = np.zeros((L, nq), dtype=np.float64)
    for l in range(L):
        for k in range(nq):
            idx = (k + l * nq) % N_MAX
            theta[l, k] = float(np.pi * N_MAX * fn[idx])
    return theta


def build_source_pqc(nq: int, theta: np.ndarray) -> QuantumCircuit:
    """Source PQC: Ry(θ_{l,k}) + ring-CNOT po sloju."""
    qc = QuantumCircuit(nq, name="source")
    L = int(theta.shape[0])
    for l in range(L):
        for k in range(nq):
            qc.ry(float(theta[l, k]), k)
        for k in range(nq - 1):
            qc.cx(k, k + 1)
        if nq > 1:
            qc.cx(nq - 1, 0)
    return qc


# =========================
# Target PQC — transfer θ* + HEAD slojevi
# =========================
def build_target_pqc(
    nq: int,
    theta_src: np.ndarray,
    L_tgt: int,
    head_scale: float,
) -> QuantumCircuit:
    """Target = source(frozen θ*) ⊕ L_tgt HEAD slojeva Ry(head_scale · θ*_last · (1+0.1·l))."""
    qc = QuantumCircuit(nq, name="target")

    # 1) Source deo (frozen weights)
    L_src = int(theta_src.shape[0])
    for l in range(L_src):
        for k in range(nq):
            qc.ry(float(theta_src[l, k]), k)
        for k in range(nq - 1):
            qc.cx(k, k + 1)
        if nq > 1:
            qc.cx(nq - 1, 0)

    # 2) HEAD slojevi — parametri preuzeti iz poslednjeg sloja source-a
    theta_last = theta_src[-1]
    for l in range(L_tgt):
        factor = head_scale * (1.0 + 0.1 * l)
        for k in range(nq):
            qc.ry(float(factor * theta_last[k]), k)
        for k in range(nq - 1):
            qc.cx(k, k + 1)
    return qc


def target_state_probs(
    H: np.ndarray,
    nq: int,
    L_src: int,
    L_tgt: int,
    head_scale: float,
) -> np.ndarray:
    theta_src = source_params(H, nq, L_src)
    qc = build_target_pqc(nq, theta_src, L_tgt, head_scale)
    sv = Statevector(qc)
    p = np.abs(sv.data) ** 2
    s = float(p.sum())
    return p / s if s > 0 else p


# =========================
# Readout
# =========================
def bias_39(probs: np.ndarray, n_max: int = N_MAX) -> np.ndarray:
    b = np.zeros(n_max, dtype=np.float64)
    for idx, p in enumerate(probs):
        b[idx % n_max] += float(p)
    s = float(b.sum())
    return b / s if s > 0 else b


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pick_next_combination(probs: np.ndarray, k: int = N_NUMBERS, n_max: int = N_MAX) -> Tuple[int, ...]:
    b = bias_39(probs, n_max)
    order = np.argsort(-b, kind="stable")
    return tuple(sorted(int(o + 1) for o in order[:k]))


# =========================
# Determ. grid-optimizacija (nq, L_src, L_tgt, head_scale)
# =========================
def optimize_hparams(H: np.ndarray):
    f_csv = freq_vector(H)
    s = float(f_csv.sum())
    f_csv_n = f_csv / s if s > 0 else np.ones(N_MAX) / N_MAX
    best = None
    for nq in GRID_NQ:
        for L_src in GRID_L_SRC:
            for L_tgt in GRID_L_TGT:
                for hs in GRID_HEAD_SCALE:
                    try:
                        p = target_state_probs(H, nq, L_src, L_tgt, hs)
                        b = bias_39(p)
                        score = cosine(b, f_csv_n)
                    except Exception:
                        continue
                    key = (score, -nq, -L_src, -L_tgt, -float(hs))
                    if best is None or key > best[0]:
                        best = (
                            key,
                            dict(nq=nq, L_src=L_src, L_tgt=L_tgt, head_scale=float(hs), score=float(score)),
                        )
    return best[1] if best else None


def main() -> int:
    H = load_rows(CSV_PATH)
    if H.shape[0] < 1:
        print("premalo redova")
        return 1

    print("Q9 Transfer Learning (PQC→PQC): CSV:", CSV_PATH)
    print("redova:", H.shape[0], "| seed:", SEED)

    best = optimize_hparams(H)
    if best is None:
        print("grid optimizacija nije uspela")
        return 2
    print(
        "BEST hparam:",
        "nq=", best["nq"],
        "| L_src:", best["L_src"],
        "| L_tgt:", best["L_tgt"],
        "| head_scale:", best["head_scale"],
        "| cos(bias, freq_csv):", round(float(best["score"]), 6),
    )

    p = target_state_probs(H, best["nq"], best["L_src"], best["L_tgt"], best["head_scale"])
    pred = pick_next_combination(p)
    print("predikcija NEXT:", pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Q9 Transfer Learning (PQC→PQC): CSV: /data/loto7hh_4600_k31.csv
redova: 4600 | seed: 39
BEST hparam: nq= 6 | L_src: 3 | L_tgt: 1 | head_scale: 0.5 | cos(bias, freq_csv): 0.917664
predikcija NEXT: (9, 11, 18, 19, 21, 24, 25)
"""


"""
Q9_TransferLearning_PQC.py — tehnika: PQC → PQC parameter transfer

Source PQC:
  Ry(θ_{l,k}) po qubit-u k u sloju l + ring-CNOT entanglement,
  gde su θ_{l,k} deterministički izvedeni iz freq_vector-a celog CSV-a
  (f_norm · π · N_MAX, indeks (k + l·nq) mod N_MAX).

Transfer:
  θ* iz source PQC se preuzimaju kao „pretrained weights“ i koriste u
  target PQC (source deo „frozen“), a iznad njih se dodaju L_tgt HEAD
  slojeva sa uglovima head_scale · θ*_last · (1 + 0.1·l) + linear-CNOT.

Readout:
  Egzaktan Statevector target PQC-a → |ψ|^2 nad 2^nq stanja → bias_39
  (mod-39 agregacija) → TOP-7 = NEXT kombinacija.

Grid-pretraga:
  (nq, L_src, L_tgt, head_scale) po meri cos(bias_39, freq_csv).

Tehnike:
  Parametrizovano kvantno kolo sa deterministički preuzetim parametrima
  (bez klasičnog gradient descent / optimizera). Transfer = prenos
  θ* source → target + dodavanje head slojeva.

Prednosti:
  Čisto kvantno, bez klasičnog ML treninga.
  Parametri direktno odražavaju statistiku celog CSV-a.
  Jeftino na simulatoru (nq ≤ 6, plitka kola).

Nedostaci:
  „Transfer“ ovde je parametarski (nema klasičnog fine-tuninga); 
  kapacitet je ograničen deterministički izabranim θ* i head_scale-om.
  mod-39 readout meša stanja (nq < log2(39)).
  Mera cos(bias, freq_csv) je pristrana ka reprodukciji marginale.
"""
