"""
projection_4_3.py
--------------------
Section 4.3: projecting an ARBITRARY vector p onto the constraint set
{v : Av = c}, i.e. finding the closest point to p that satisfies the
constraints exactly.

Formula (standard least-squares / orthogonal projection onto an affine
subspace):
    v* = p - A^T (A A^T)^-1 (A p - c)

Same construction/application split as section 4.2:
  - CONSTRUCTION (done once): factorise A A^T (an m x m matrix -- small,
    since m < n). This is the expensive part.
  - APPLICATION (done many times, for different p): given the cached
    factorisation, projecting any p only needs two sparse matrix-vector
    products (A @ p and A^T @ y) plus one small m x m solve -- NOT a
    full n x n operation, and never forming A^T(AA^T)^-1 A explicitly
    (which would be dense and huge).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import time
import sys

sys.path.insert(0, '.')
from data_generation_v2 import make_constraint_matrix


def construct_projection(A_sparse):
    """
    CONSTRUCTION step: factorise A A^T once. A A^T is m x m -- small,
    since m < n by construction. Uses splu (sparse), same as section 4.2.
    """
    m, n = A_sparse.shape
    AAt = (A_sparse @ A_sparse.T).tocsc()
    lu = spla.splu(AAt)
    return {"lu": lu, "A": A_sparse, "m": m, "n": n}


def apply_projection(handle, p, c):
    """
    APPLICATION step: project ONE arbitrary vector p (length n) onto
    Av = c, using the cached factorisation. Returns v* (length n).
    No large n x n matrix is ever built.
    """
    A = handle["A"]
    r = A @ p - c              # sparse matvec: (m,)
    y = handle["lu"].solve(r)  # small m x m solve (reuses factorisation)
    v_star = p - A.T @ y       # sparse matvec: (n,)
    return v_star


def apply_projection_batch(handle, P, c):
    """
    Same as apply_projection, but for MANY vectors p at once (P is
    n x X, columns are individual p vectors) -- much faster than a
    Python loop, since splu.solve accepts multiple right-hand sides.
    """
    A = handle["A"]
    R = A @ P - c[:, None]        # (m, X)
    Y = handle["lu"].solve(R)     # (m, X), one batched solve
    V_star = P - A.T @ Y          # (n, X)
    return V_star


# ---------------------------------------------------------------
# Quick correctness self-test
# ---------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(0)
    n, m = 200, 20
    A_sparse, B_cols, C_cols = make_constraint_matrix(n, m, random_state=0)
    v_true = np.random.rand(n)
    c = (A_sparse @ v_true)  # a solvable right-hand side

    handle = construct_projection(A_sparse)

    p = np.random.rand(n)  # arbitrary point, doesn't satisfy Av=c
    v_star = apply_projection(handle, p, c)
    residual = np.linalg.norm(A_sparse @ v_star - c)
    print(f"Single projection: ||A v* - c|| = {residual:.2e} (should be ~0)")

    # batch check
    P = np.random.rand(n, 100)
    V = apply_projection_batch(handle, P, c)
    residual_batch = np.linalg.norm(A_sparse @ V - c[:, None])
    print(f"Batch projection (100 vectors): ||A V - c|| = {residual_batch:.2e} (should be ~0)")
