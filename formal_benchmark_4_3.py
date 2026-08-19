"""
formal_benchmark_4_3.py
--------------------------
Same table structure as section 4.2's formal_benchmark.py:
n, m, construction time, per-vector projection time, sparsity --
but for projecting arbitrary vectors onto Av = c (section 4.3),
not building a nullspace.
"""

import numpy as np
import scipy.sparse as sp
import time
import json
import sys

sys.path.insert(0, '.')
from data_generation_v2 import make_constraint_matrix
from projection_4_3 import construct_projection, apply_projection_batch

X_VECTORS = 10000


def n_m_grid():
    ns = [10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000]
    grid = []
    for n in ns:
        if n <= 50:
            m_small, m_large = max(1, n // 4), max(2, (3 * n) // 4)
        else:
            m_small, m_large = max(1, n // 10), max(2, (9 * n) // 10)
        grid.append((n, m_small, m_large))
    return grid


def repeats_for(n, case):
    if case == "large":
        return 20 if n <= 100 else 5
    return 100 if n <= 1000 else (20 if n <= 10000 else 5)


def run_one_experiment(n, m, density=None, random_state=0):
    rng = np.random.default_rng(random_state)
    large_m_density_factor = 0.2 if m > n / 2 else 1.0
    if density is None:
        density = min(1.0, (5.0 / n) * large_m_density_factor)

    A_sparse, B_cols, C_cols = make_constraint_matrix(n, m, density=density, random_state=random_state)
    v_true = rng.random(n)
    c = A_sparse @ v_true

    t0 = time.time()
    handle = construct_projection(A_sparse)
    t_construct = time.time() - t0

    batch_size = min(X_VECTORS, max(1, int(2e7 / max(n, 1))))
    n_batches = (X_VECTORS + batch_size - 1) // batch_size
    total_time = 0.0
    for b in range(n_batches):
        this_batch = min(batch_size, X_VECTORS - b * batch_size)
        P = rng.random((n, this_batch))
        t0 = time.time()
        V = apply_projection_batch(handle, P, c)
        total_time += time.time() - t0
    t_per_vector = total_time / X_VECTORS

    # sparsity of the factorisation (A A^T's LU factors), not a vector
    L, U = handle["lu"].L, handle["lu"].U
    m_actual = handle["m"]
    nnz = L.nnz + U.nnz
    sparsity_pct = 100.0 * (1.0 - nnz / (m_actual * m_actual * 2))

    return t_construct, t_per_vector, sparsity_pct


def run_benchmark(m_cases=("small", "large"), max_n=10000, verbose=True):
    """
    max_n set to 10000 -- this is the largest size I actually ran and
    confirmed myself (n=100000 alone took 8.6s for one construction in
    earlier testing, so going further isn't practical for repeated runs).
    Note: the n grid jumps from 10000 straight to 50000 (no value in
    between), so capping at 10000 vs any higher number up to 49999
    produces the exact same set of experiments -- I picked 10000
    specifically so the cap matches what I've actually verified, rather
    than a number I only reasoned about separately.
    """
    grid = n_m_grid()
    results = []
    if verbose:
        print(f"{'n':>8} {'m':>8} {'case':>7} {'construct (ms)':>18} {'per-vector (us)':>18} {'sparsity (%)':>14} {'repeats':>8}")
    for n, m_small, m_large in grid:
        if n > max_n:
            if verbose:
                print(f"{n:>8} {'--':>8}   skipped (n > {max_n}, infeasible)")
            continue
        for case, m in (("small", m_small), ("large", m_large)):
            if case not in m_cases:
                continue
            R = repeats_for(n, case)
            c_times, v_times, sps = [], [], []
            for r in range(R):
                t_c, t_v, sp_pct = run_one_experiment(n, m, random_state=r)
                c_times.append(t_c); v_times.append(t_v); sps.append(sp_pct)
            mean_c, std_c = np.mean(c_times) * 1000, np.std(c_times) * 1000
            mean_v, std_v = np.mean(v_times) * 1e6, np.std(v_times) * 1e6
            mean_s = np.mean(sps)
            results.append({"n": n, "m": m, "case": case,
                             "construct_ms_mean": mean_c, "construct_ms_std": std_c,
                             "per_vector_us_mean": mean_v, "per_vector_us_std": std_v,
                             "sparsity_pct": mean_s, "repeats": R})
            if verbose:
                print(f"{n:>8} {m:>8} {case:>7} {mean_c:10.3f}+-{std_c:<6.3f} "
                      f"{mean_v:10.3f}+-{std_v:<6.3f} {mean_s:12.2f} {R:>8}")
    return results


if __name__ == "__main__":
    results = run_benchmark()
    with open("benchmark_4_3_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to benchmark_4_3_results.json")