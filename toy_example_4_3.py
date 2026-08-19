"""
toy_example_4_3.py
---------------------
A small, easy-to-read walkthrough of section 4.3 (projecting an
arbitrary point p onto the constraint set Av = c), separate from
the benchmark/test code.

Uses a tiny example (n=8 variables, m=3 constraints) so every number
can be printed and checked by eye.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

np.set_printoptions(precision=3, suppress=True)

print("=" * 70)
print("TOY EXAMPLE: section 4.3 -- projecting a point onto Av = c")
print("=" * 70)

# ---------------------------------------------------------------
# Step 1: a small, concrete A and c
# ---------------------------------------------------------------
n, m = 8, 3
np.random.seed(42)
A = np.round(np.random.rand(m, n), 2)
v_true = np.round(np.random.rand(n), 2)   # some point that DOES satisfy Av=c
c = A @ v_true

print(f"\nStep 1: our constraint matrix A, shape ({m}, {n}), and c, shape ({m},)")
print("A =")
print(A)
print(f"c = {np.round(c, 3)}")
print(f"(c was built from a known valid point, so we know a solution exists)")


# ---------------------------------------------------------------
# Step 2: an arbitrary point p that does NOT satisfy Av = c
# ---------------------------------------------------------------
p = np.round(np.random.rand(n), 2)
print(f"\nStep 2: an arbitrary point p, shape ({n},) -- NOT assumed to satisfy Av=c")
print(f"p = {p}")
print(f"Check: A @ p = {np.round(A @ p, 3)}  (this does NOT equal c, as expected)")


# ---------------------------------------------------------------
# Step 3: CONSTRUCTION -- factorise A A^T once (this is the
# expensive part, reused for every point we want to project)
# ---------------------------------------------------------------
print("\n" + "-" * 70)
print("Step 3 (CONSTRUCTION, done once): factorise A @ A^T")
print("-" * 70)

AAt = A @ A.T
print(f"A @ A^T, shape ({m}, {m}):")
print(AAt)

AAt_sparse = sp.csc_matrix(AAt)
lu = spla.splu(AAt_sparse)
print("\nFactorised with splu. This factorisation gets REUSED for every")
print("point we project -- we don't redo this step each time.")


# ---------------------------------------------------------------
# Step 4: APPLICATION -- project THIS specific point p
# ---------------------------------------------------------------
print("\n" + "-" * 70)
print("Step 4 (APPLICATION, done per point): project p using the formula")
print("v* = p - A^T (A A^T)^-1 (A p - c)")
print("-" * 70)

r = A @ p - c
print(f"r = A @ p - c = {np.round(r, 3)}")

y = lu.solve(r)
print(f"y = solve(A A^T, r) = {np.round(y, 3)}   <- reuses the factorisation from step 3")

v_star = p - A.T @ y
print(f"\nv* = p - A^T @ y = {np.round(v_star, 3)}")


# ---------------------------------------------------------------
# Step 5: check it's actually correct
# ---------------------------------------------------------------
print("\n" + "-" * 70)
print("Step 5: check A @ v* == c -- confirms v* is a valid point")
print("-" * 70)
print(f"A @ v* = {np.round(A @ v_star, 6)}")
print(f"c      = {np.round(c, 6)}")
print(f"Match: {np.allclose(A @ v_star, c)}")


# ---------------------------------------------------------------
# Step 6: project a SECOND point, showing the factorisation reuse
# ---------------------------------------------------------------
print("\n" + "-" * 70)
print("Step 6: project a DIFFERENT point p2, reusing the SAME factorisation")
print("(this is the whole point of separating construction from application)")
print("-" * 70)

p2 = np.round(np.random.rand(n), 2)
r2 = A @ p2 - c
y2 = lu.solve(r2)   # same lu object as before -- no re-factorising
v_star2 = p2 - A.T @ y2

print(f"p2 = {p2}")
print(f"v*2 = {np.round(v_star2, 3)}")
print(f"Check A @ v*2 == c: {np.allclose(A @ v_star2, c)}")

print("\n" + "=" * 70)
print("Summary: factorise A@A^T ONCE, then any number of points can be")
print("projected cheaply (one small matrix solve each), without ever")
print("re-factorising or forming a large n x n matrix.")
print("=" * 70)
