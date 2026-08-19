"""
nullspace_methods.py
---------------------
This week's task: for section 5.2 (and 4.2), build a nullspace basis
for the constraint matrix A, THREE ways:
  1. QR-based        (paper's main method)
  2. Textbook version (reorder columns A = [B C], solve directly)
  3. LU version       (same B/C split, but using splu on B for speed)

Note: A here is typically WIDE (m rows, d columns, m < d) -- this is
the constraint matrix (few constraints, many fuzzy-measure variables),
NOT the tall full-column-rank A from data_generation.py. The nullspace
only makes sense (and is non-trivial) for a wide, full-ROW-rank matrix.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg


def nullspace_qr(A_dense):
    """
    Method 1a: QR-based nullspace, dense/complete QR (the paper's main
    approach, Section 4.2).
    A^T = Q R. The last (d - m) columns of Q span the nullspace of A.
    """
    m, d = A_dense.shape
    Q, R = np.linalg.qr(A_dense.T, mode='complete')
    return Q[:, m:]


def nullspace_qr_sparse(A_sparse):
    """
    Method 1b: QR-based nullspace using a SPARSE QR routine (SuiteSparseQR
    via the sparseqr package), instead of the dense complete QR above.
    Should give the same subspace, but scales much better for large,
    genuinely sparse A -- the dense version densifies internally, which
    defeats the point of sparsity for big problems.
    """
    import sparseqr
    m, d = A_sparse.shape
    Q, R, E, rank = sparseqr.qr(A_sparse.T.tocsc())
    Q_dense = np.asarray(Q.todense())
    return Q_dense[:, m:]


def nullspace_qr_pyspqr(A_sparse):
    """
    Method 1b (alternative): QR-based nullspace using pyspqr, which --
    unlike sparseqr -- ships pre-built Windows wheels, so it installs
    with a plain `pip install pyspqr`, no compiler or conda needed.

    This now DELEGATES to methods_explicit.py's factorise/apply
    functions, rather than having its own separate copy of the same
    logic. Reason: an earlier version of this function had its own
    copy, which fell out of sync with methods_explicit.py after fixes
    were made there (buffer reuse, and an explicit explanation of why
    r is not used). Delegating avoids that happening again.

    Note: the underlying C library (CHOLMOD/SuiteSparseQR) prints some
    diagnostic lines to the console when this runs -- this is normal,
    not an error, and doesn't affect the result. (Only suppressed in
    the OS-level way inside methods_explicit.py's factorise function.)
    """
    from methods_explicit import qr_sparse_pyspqr_factorise, qr_sparse_pyspqr_apply
    m, d = A_sparse.shape
    q, r, m_, n_ = qr_sparse_pyspqr_factorise(A_sparse)

    NS = np.zeros((d, d - m))
    buf = np.zeros(d)
    for i in range(d - m):
        e = np.zeros(d - m); e[i] = 1.0
        NS[:, i] = qr_sparse_pyspqr_apply(q, m, d, e, buf=buf)
    return NS


def nullspace_svd(A_dense):
    """
    Method 1c: SVD-based nullspace.
    A = U S V^T. The columns of V corresponding to (near-)zero singular
    values span the nullspace of A. This is often the most NUMERICALLY
    ROBUST way to get a nullspace (better behaved than QR when A is
    close to rank-deficient), though usually more expensive to compute.
    """
    m, d = A_dense.shape
    U, S, Vt = np.linalg.svd(A_dense, full_matrices=True)
    # the last (d - m) rows of Vt (columns of V) span the nullspace,
    # since only the first m singular values are (generically) non-zero
    return Vt[m:, :].T


def nullspace_textbook(A_dense):
    """
    Method 2: textbook version, splitting columns into a solvable block
    and a free block.
    Reorder columns of A so A = [B C], with B square and invertible
    (m x m). Then for Av = 0: B x_B + C x_C = 0  =>  x_B = -B^-1 C x_C.
    Free variables x_C = e_j (unit vectors) give the basis, one column
    at a time. Uses a plain, direct solve (np.linalg.solve) for B^-1 C
    -- this is the "by hand" version, not optimised for sparsity/speed.
    """
    m, d = A_dense.shape
    _, _, P = scipy.linalg.qr(A_dense, pivoting=True, mode='economic')
    B_cols, C_cols = P[:m], P[m:]

    B = A_dense[:, B_cols]
    C = A_dense[:, C_cols]

    d_free = d - m
    NS = np.zeros((d, d_free))
    # Solve B @ X = -C for ALL free columns at once (still "textbook":
    # a direct solve, not a reusable factorisation)
    X = np.linalg.solve(B, -C)
    for j in range(d_free):
        NS[B_cols, j] = X[:, j]
        NS[C_cols[j], j] = 1.0
    return NS


def nullspace_lu(A_sparse):
    """
    Method 3: LU-based nullspace, using splu (checking specifically
    that a sparse format is used here, not dense).
    Same B/C split as the textbook method, but B is LU-factorised ONCE
    with splu (works because B is square), and that single factorisation
    is reused to solve for every free-variable column. This is the
    sparse-friendly, faster version for repeated solves.
    """
    A_csc = A_sparse.tocsc()
    m, d = A_csc.shape

    _, _, P = scipy.linalg.qr(A_csc.toarray(), pivoting=True, mode='economic')
    B_cols, C_cols = P[:m], P[m:]

    B = A_csc[:, B_cols].tocsc()
    C = A_csc[:, C_cols].tocsc()

    lu = spla.splu(B)  # ONE LU factorisation, reused below

    d_free = d - m
    NS = np.zeros((d, d_free))
    for j in range(d_free):
        c_j = C[:, j].toarray().ravel()
        NS[B_cols, j] = -lu.solve(c_j)
        NS[C_cols[j], j] = 1.0
    return NS


def same_subspace(NS1, NS2, tol=1e-8):
    """Check two nullspace bases span the same subspace (not necessarily
    the same basis vectors, just the same overall space)."""
    combined_rank = np.linalg.matrix_rank(np.hstack([NS1, NS2]), tol=tol)
    return combined_rank == NS2.shape[1]


if __name__ == "__main__":
    np.random.seed(7)
    m, d = 4, 11   # wide constraint matrix: 4 constraints, 11 variables
    A_dense = np.random.rand(m, d)
    A_sparse = sp.csr_matrix(A_dense)

    NS_qr = nullspace_qr(A_dense)
    NS_svd = nullspace_svd(A_dense)
    NS_textbook = nullspace_textbook(A_dense)
    NS_lu = nullspace_lu(A_sparse)

    methods = [
        ("QR (dense)", NS_qr),
        ("SVD", NS_svd),
        ("textbook", NS_textbook),
        ("LU", NS_lu),
    ]

    try:
        NS_qr_sparse = nullspace_qr_sparse(A_sparse)
        methods.insert(1, ("QR (sparse, sparseqr)", NS_qr_sparse))
    except ModuleNotFoundError:
        print("Note: sparseqr is not installed, so QR (sparse, sparseqr) is skipped.")
        print("This needs SuiteSparse installed (see WSL2 setup notes).\n")

    try:
        NS_qr_pyspqr = nullspace_qr_pyspqr(A_sparse)
        methods.insert(1, ("QR (sparse, pyspqr)", NS_qr_pyspqr))
    except ModuleNotFoundError:
        print("Note: pyspqr is not installed, so QR (sparse, pyspqr) is skipped.")
        print("Install with: pip install pyspqr (pre-built wheel, no compiler needed).\n")

    print("Shapes:", {name: NS.shape for name, NS in methods})
    print()
    for name, NS in methods:
        ok = np.allclose(A_dense @ NS, 0, atol=1e-8)
        print(f"A @ {name} nullspace ~= 0 : {ok}")

    print()
    base_name, base_NS = methods[0]
    for name, NS in methods[1:]:
        print(f"{base_name} and {name} span the same subspace:", same_subspace(base_NS, NS))