# Simple, exact, compact check using Fractions and NumPy (dtype=object).
# It decides whether h_{j1} and h_{j2} induce the same affine hyperplane on W := ⋂_{i in I} h_i.

from fractions import Fraction as F
from time import perf_counter

import numpy as np

from src.cdd_backend import CDDBackend
from src.utils import get_planes
from src.whitney import (
    get_resonance_arrangement,
    get_simplex_inequalities,
    planes_intersect_interior,
    planes_intersect_interior_cdd,
)


def rref(A, b):
    A = A.copy().astype(object)
    b = b.copy().astype(object).reshape(-1, 1)
    m, n = A.shape
    row = 0
    pivots = []
    for col in range(n):
        if row == m:
            break
        # find pivot
        piv = None
        for r in range(row, m):
            if A[r, col] != 0:
                piv = r
                break
        if piv is None:
            continue
        # swap
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
            b[[row, piv]] = b[[piv, row]]
        # scale
        inv = F(1, 1) / A[row, col]
        A[row, :] = [inv * x for x in A[row, :]]
        b[row, 0] = inv * b[row, 0]
        # eliminate
        for r in range(m):
            if r != row and A[r, col] != 0:
                factor = A[r, col]
                A[r, :] = [x - factor * y for x, y in zip(A[r, :], A[row, :])]
                b[r, 0] = b[r, 0] - factor * b[row, 0]
        pivots.append(col)
        row += 1
    return A, b.flatten(), pivots


def nonempty_intersection_rref(hyperplanes):
    n = hyperplanes[0][0].shape[0]
    m = len(hyperplanes)
    A = np.array([hyperplanes[i][0] for i in range(m)], dtype=object)
    b = np.array([hyperplanes[i][1] for i in range(m)], dtype=object)
    A_rref, b_rref, pivots = rref(A, b)
    # check inconsistency
    for r in range(A_rref.shape[0]):
        if all(A_rref[r, c] == 0 for c in range(A_rref.shape[1])) and b_rref[r] != 0:
            return False
    return True


def nullspace_basis_from_rref(A_rref, pivots, n):
    pivot_set = set(pivots)
    frees = [j for j in range(n) if j not in pivot_set]
    B = []
    # rows corresponding to pivot order map to pivot columns
    pivot_row_for_col = {p: i for i, p in enumerate(pivots)}
    for f in frees:
        v = [F(0, 1)] * n
        v[f] = F(1, 1)
        for p in pivots:
            r = pivot_row_for_col[p]
            v[p] = -A_rref[r, f]
        B.append(v)
    return np.array(B, dtype=object).T  # shape (n, k)


def particular_solution_from_rref(b_rref, pivots, n):
    x = np.array([F(0, 1)] * n, dtype=object)
    for r, p in enumerate(pivots):
        x[p] = b_rref[r]
    return x


def proportional(v, w):
    # Decide if vectors v and w in Q^{k+1} are proportional
    # Handle zero vectors
    all_zero_v = all(x == 0 for x in v)
    all_zero_w = all(x == 0 for x in w)
    if all_zero_v and all_zero_w:
        return True
    if all_zero_v or all_zero_w:
        return False
    # Find first non-zero to set ratio
    i = next(i for i, (x, y) in enumerate(zip(v, w)) if x != 0 or y != 0)
    if v[i] == 0 or w[i] == 0:
        # if exactly one is zero at this index, not proportional
        pass
    # Check cross-multiplication for all pairs i
    # More compact: ensure v[i]*w[j] == v[j]*w[i] for all j
    for j in range(len(v)):
        if v[i] * w[j] != v[j] * w[i]:
            return False
    return True


def same_in_LI(hyperplanes, I, j1, j2):
    # hyperplane format: (a: np.array(dtype=object of Fractions), b: Fraction) meaning a^T x = b
    n = hyperplanes[0][0].shape[0]  # ambient dimension
    if len(I) == 0:
        # W = whole space
        a1, b1 = hyperplanes[j1]
        a2, b2 = hyperplanes[j2]
        v1 = list(a1) + [b1]
        v2 = list(a2) + [b2]
        return proportional(v1, v2)
    A = np.array([hyperplanes[i][0] for i in I], dtype=object)
    b = np.array([hyperplanes[i][1] for i in I], dtype=object)
    # RREF of augmented to check consistency and to get x0
    A_rref, b_rref, pivots = rref(A, b)
    # inconsistency: 0 = nonzero
    for r in range(A_rref.shape[0]):
        if all(A_rref[r, c] == 0 for c in range(A_rref.shape[1])) and b_rref[r] != 0:
            return True  # W empty ⇒ both intersections empty ⇒ equal inside W
    x0 = particular_solution_from_rref(b_rref, pivots, n)
    B = nullspace_basis_from_rref(A_rref, pivots, n)  # shape (n,k)
    k = B.shape[1] if B.size else 0

    # Restrict h_j1 and h_j2
    def restrict(j):
        a, b = hyperplanes[j]
        alpha = (a @ B) if k > 0 else np.array([], dtype=object)
        c = b - (a @ x0)
        return alpha.tolist(), c

    alpha1, c1 = restrict(j1)
    alpha2, c2 = restrict(j2)
    # Cases
    if all(x == 0 for x in alpha1) and all(x == 0 for x in alpha2):
        return (c1 == 0 and c2 == 0) or (c1 != 0 and c2 != 0)
    if all(x == 0 for x in alpha1) or all(x == 0 for x in alpha2):
        return False
    v1 = alpha1 + [c1]
    v2 = alpha2 + [c2]
    return proportional(v1, v2)


def unique_in_J(
    j: int, I: list[int], J: list[int], hyperplanes: list[tuple[np.ndarray, F]]
) -> bool:
    """Check if hyperplane at index idx is unique in J when restricted to W = ∩_{i in I} h_i."""
    for j_ in J:
        if j_ != j:
            if same_in_LI(hyperplanes, I, j, j_):
                return False
    return True


def empty(
    j: int,
    I: list[int],
    hyperplanes: list[tuple[np.ndarray, F]],
    inequalities: list[tuple[np.ndarray, F]],
    lp_solver: CDDBackend,
) -> bool:
    """Check if hyperplane at index j intersects W = ∩_{i in I} h_i."""
    if not inequalities:
        # No inequalities: just check intersection of hyperplanes
        h_j = hyperplanes[j]
        return nonempty_intersection_rref([hyperplanes[i] for i in I] + [h_j]) is False
    # With inequalities: check intersection of hyperplanes and inequalities
    lp_result = lp_solver.solve(eq_idx=I + [j])
    return not lp_result["interior"]


def delition_restriction(
    I: list[int],
    J: list[int],
    hyperplanes: list[tuple[np.ndarray, F]],
    inequalities: list[tuple[np.ndarray, F]],
    lp_solver: CDDBackend,
):
    """Perform deletion-restriction on hyperplanes with indices in I and J."""
    # print(f"delition_restriction called with I={I}, J={J}")
    if not J:
        # print("No more hyperplanes in J; returning 1.")
        return 1

    j = J[0]
    is_empty = empty(j, I, hyperplanes, inequalities, lp_solver)
    if not is_empty and unique_in_J(j, I, J, hyperplanes):
        # print(
        #     f"Hyperplane {j} is unique in J={J} when restricted to W=∩_I h_i with I={I}."
        # )
        return delition_restriction(
            I, J[1:], hyperplanes, inequalities, lp_solver
        ) + delition_restriction(I + [j], J[1:], hyperplanes, inequalities, lp_solver)
    else:
        # print(
        #     f"Hyperplane {j} is NOT unique in J={J} when restricted to W=∩_I h_i with I={I}."
        # )
        # Deletion
        return delition_restriction(I, J[1:], hyperplanes, inequalities, lp_solver)


def number_of_regions(
    hyperplanes: list[tuple[np.ndarray, F]], inequalities: list[tuple[np.ndarray, F]]
):
    """Compute the number of regions of the arrangement of hyperplanes."""
    I: list[int] = []
    J = list(range(len(hyperplanes)))
    lp_solver = CDDBackend(hyperplanes, inequalities)
    return delition_restriction(I, J, hyperplanes, inequalities, lp_solver)


n, r, use_epsilons = 1, 7, False
planes = get_planes(n, r, 0, use_epsilons=use_epsilons)
hyperplanes = [(v, k) for v, ks in planes for k in ks]
# hyperplanes = get_resonance_arrangement(5)
# Toy example: x=0, y=0, x+y=1
# hyperplanes = [
#     (np.array([F(1, 1), F(0, 1)], dtype=object), F(0, 1)),  # x=0
#     (np.array([F(0, 1), F(1, 1)], dtype=object), F(0, 1)),  # y=0
#     (np.array([F(1, 1), F(1, 1)], dtype=object), F(1, 1)),  # x+y=1
# ]
inequalities = get_simplex_inequalities(n, r, use_epsilons=use_epsilons)
# inequalities = []
start = perf_counter()
num_regions = number_of_regions(hyperplanes, inequalities)
end = perf_counter()
print(
    f"Number of regions for n={n}, r={r}: {num_regions}, computed in {end - start:.3f} seconds"
)

# ---------- Check with the example from the explanation ----------
# Ambient R^3
# h1: x + y + z = 1
# h2: x - z = 0
# W is a line.
# h:  x = 0
# h': x + z = 0  (these should be the same on W)


# def vec(*xs):
#     return np.array([F(x, 1) for x in xs], dtype=object)


# hyperplanes = [
#     (vec(1, 1, 1), F(1, 1)),  # h0  (our h1 in text)
#     (vec(1, 0, -1), F(0, 1)),  # h1  (our h2 in text)
#     (vec(1, 0, 0), F(0, 1)),  # h2  (h)
#     (vec(1, 0, 1), F(0, 1)),  # h3  (h')
# ]

# I = [0, 1]  # indices for W
# j1 = 2  # h
# j2 = 3  # h'

# print("Same inside W:", same_in_W(hyperplanes, I, j1, j2))

# # A quick negative check: compare h (x=0) with x=1 inside the same W; not the same.
# hyperplanes_neg = hyperplanes + [(vec(1, 0, 0), F(1, 1))]  # h4: x = 1
# print("Same inside W (negative case):", same_in_W(hyperplanes_neg, I, j1, 4))
