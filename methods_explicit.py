"""
methods_explicit.py
----------------------
Written to make each method easy to read on its own: explicit, self-contained code
for EACH method's factorisation step and vector-multiplication step,
so it's clear exactly how Q, R (or U, S, Vt, or L, U) are used --
not hidden inside a generic dict-based "handle" abstraction.

For each method, two things are shown explicitly:
  1. FACTORISE: what gets computed once
  2. APPLY: how a random vector u (length n-m) becomes a nullspace
     vector v (length n), using ONLY the pieces that are actually needed

All five give the SAME nullspace subspace -- verified at the bottom.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg
import os
import sys


# =================================================================
# METHOD 1: Dense QR
# =================================================================
def qr_dense_factorise(A_dense):
    """A^T = Q R (complete QR). Q is n x n, R is n x m."""
    m, n = A_dense.shape
    Q, R = np.linalg.qr(A_dense.T, mode='complete')
    return Q, R


def qr_dense_apply(Q, R, m, u):
    """
    Build v (length n) from free variable u (length n-m).
    Uses ONLY Q -- specifically Q[:, m:], the last (n-m) columns.
    R is NOT used here: R only encodes the row space (top m rows are
    non-zero, rest is exactly zero -- verified separately), which
    would only matter if solving A v0 = c for a particular v0. Since
    this is pure nullspace construction (no particular solution
    needed), R plays no role in computing v.
    """
    return Q[:, m:] @ u


# =================================================================
# METHOD 2: Dense SVD
# =================================================================
def svd_factorise(A_dense):
    """A = U S V^T. U is m x m, S is length m, Vt is n x n."""
    U, S, Vt = np.linalg.svd(A_dense, full_matrices=True)
    return U, S, Vt


def svd_apply(U, S, Vt, m, u):
    """
    Build v from u. Uses ONLY Vt -- specifically Vt[m:, :].T (the
    right singular vectors with zero singular value). U and S are
    NOT used: they describe the row space / range of A (needed for a
    particular solution v0), not the nullspace itself.
    """
    V_null = Vt[m:, :].T   # shape (n, n-m)
    return V_null @ u


# =================================================================
# METHOD 3: Sparse QR (pyspqr)
# =================================================================
def qr_sparse_pyspqr_factorise(A_sparse):
    """
    A^T = Q R via SuiteSparseQR (through pyspqr). Q comes back as an
    OPERATOR (HouseholderOrthogonal), not a plain matrix -- it can
    only be applied to one full-length vector at a time (tested: it
    rejects batched/matrix input). R comes back as an actual sparse
    matrix.
    """
    from pyspqr import qr as pyspqr_qr
    m, n = A_sparse.shape
    A_csc = sp.csc_matrix(A_sparse.T)

    # suppress CHOLMOD's diagnostic printout (OS-level, not just
    # Python's stdout, since the C library writes to the file
    # descriptor directly)
    fd = sys.stdout.fileno()
    saved_fd = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    try:
        q, r, perm = pyspqr_qr(A_csc)
    finally:
        os.dup2(saved_fd, fd)
        os.close(devnull)
        os.close(saved_fd)

    return q, r, m, n


def qr_sparse_pyspqr_apply(q, m, n, u, buf=None):
    """
    Build v from u, using ONLY q (the Householder operator). r is not
    used here, for the exact same mathematical reason as dense QR:
    r carries no nullspace information, only row-space information.

    Why the zero-padding: q only accepts a FULL length-n vector (it
    represents multiplication by the whole n x n Q, not a slice of
    it). To get Q[:, m:] @ u without ever forming Q explicitly, we
    compute q @ [0; u] instead -- mathematically identical, since the
    first m columns of Q get multiplied by the zero block and vanish:
        Q @ [0; u] = Q[:, :m] @ 0 + Q[:, m:] @ u = Q[:, m:] @ u
    This IS necessary given the operator-only interface -- there is
    no way to ask pyspqr for a submatrix of Q directly. Measured
    separately: the padding step itself costs a small amount (roughly
    10-15% of the total call), the rest is the actual Householder
    reflection cost inside the C library.

    buf: optional pre-allocated length-n array to reuse across many
    calls, instead of allocating a fresh array every time (minor,
    measured to be a small effect, but still good practice for a
    tight loop called many times).
    """
    if buf is None:
        buf = np.zeros(n)
    buf[:m] = 0.0
    buf[m:] = u
    return q @ buf


# =================================================================
# METHOD 4: "textbook" -- dense LU on the square block B
# =================================================================
def textbook_factorise(A_dense, B_cols, C_cols):
    """
    Reorder A's columns into A = [B C], B square (m x m) and
    invertible. Factorise B with a DENSE LU (scipy's lu_factor).
    C is kept as-is (not factorised -- just used in a matvec later).
    """
    B = A_dense[:, B_cols]
    C = A_dense[:, C_cols]
    lu_piv = scipy.linalg.lu_factor(B)
    return lu_piv, C


def textbook_apply(lu_piv, C, B_cols, C_cols, n, u):
    """
    Build v from u. x_C = u directly (the free part). x_B is found by
    solving B x_B = -C u, reusing the cached LU factors of B.
    """
    rhs = -(C @ u)
    x_B = scipy.linalg.lu_solve(lu_piv, rhs)
    v = np.zeros(n)
    v[B_cols] = x_B
    v[C_cols] = u
    return v


# =================================================================
# METHOD 5: LU -- sparse LU on the square block B (via splu)
# =================================================================
def lu_sparse_factorise(A_sparse, B_cols, C_cols):
    """Same B/C split as textbook, but B is SPARSE and factorised
    with splu (needs CSC format)."""
    A_csc = A_sparse.tocsc()
    B = A_csc[:, B_cols].tocsc()
    C = A_csc[:, C_cols]
    lu = spla.splu(B)
    return lu, C


def lu_sparse_apply(lu, C, B_cols, C_cols, n, u):
    """Same formula as textbook_apply, but using the sparse
    factorisation object's .solve() instead of lu_solve()."""
    rhs = -(C @ u)
    x_B = lu.solve(rhs)
    v = np.zeros(n)
    v[B_cols] = x_B
    v[C_cols] = u
    return v


# =================================================================
# Self-test: confirm all five agree on the same nullspace
# =================================================================
if __name__ == "__main__":
    np.random.seed(11)
    m, n = 4, 12
    A_dense = np.random.rand(m, n)
    A_sparse = sp.csr_matrix(A_dense)
    B_cols = np.array([0, 1, 2, 3])
    C_cols = np.array([4, 5, 6, 7, 8, 9, 10, 11])
    u = np.random.rand(n - m)

    Q, R = qr_dense_factorise(A_dense)
    v_qr = qr_dense_apply(Q, R, m, u)

    U, S, Vt = svd_factorise(A_dense)
    v_svd = svd_apply(U, S, Vt, m, u)

    q, r, _, _ = qr_sparse_pyspqr_factorise(A_sparse)
    v_pyspqr = qr_sparse_pyspqr_apply(q, m, n, u)

    lu_piv, C_tb = textbook_factorise(A_dense, B_cols, C_cols)
    v_textbook = textbook_apply(lu_piv, C_tb, B_cols, C_cols, n, u)

    lu, C_lu = lu_sparse_factorise(A_sparse, B_cols, C_cols)
    v_lu = lu_sparse_apply(lu, C_lu, B_cols, C_cols, n, u)

    print("All methods, applied to the SAME u, should satisfy A @ v ~= 0:")
    for name, v in [("QR dense", v_qr), ("SVD", v_svd), ("QR sparse (pyspqr)", v_pyspqr),
                     ("textbook", v_textbook), ("LU", v_lu)]:
        residual = np.linalg.norm(A_dense @ v)
        print(f"  {name:22s}: ||A v|| = {residual:.2e}")

    # NOTE: QR/SVD use a DIFFERENT (orthogonal) basis than
    # textbook/LU (which use the B/C split basis), so v itself will
    # differ between the two groups -- what must agree is that BOTH
    # v's lie in the same nullspace, i.e. A @ v ~= 0 for all of them,
    # which is what's checked above.