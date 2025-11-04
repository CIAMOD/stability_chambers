# Simple, exact, compact check using Fractions and NumPy (dtype=object).
# It decides whether h_{j1} and h_{j2} induce the same affine hyperplane on W := ⋂_{i in I} h_i.

from time import perf_counter

import numpy as np
from cdd.gmp import LPSolverType
from cfractions import Fraction as F

from src.cdd_backend import kFaceCDDBackend
from src.utils import get_planes
from src.whitney import (
    get_resonance_arrangement,
    get_simplex_inequalities,
    planes_intersect_interior,
    planes_intersect_interior_cdd,
)


def rref(A, b):
    # Exact RREF of A x = b over Fractions; returns (A_rref, b_rref, pivots)
    A = A.astype(object).copy()
    b = np.asarray(b, dtype=object).reshape(-1).copy()
    m, n = A.shape
    row = 0
    pivots = []

    for col in range(n):
        if row == m:
            break
        # find pivot in column col at or below row
        col_slice = A[row:, col]
        # np.nonzero works with dtype=object for != 0
        nz = np.nonzero(col_slice != 0)[0]
        if nz.size == 0:
            continue
        piv = row + nz[0]

        # swap rows row <-> piv
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
            b[[row, piv]] = b[[piv, row]]

        # scale pivot row to make pivot exactly 1
        inv = F(1, 1) / A[row, col]
        A[row, :] = A[row, :] * inv
        b[row] = b[row] * inv

        # eliminate this column in all other rows
        # vectorised row ops over dtype=object
        for r in range(m):
            if r != row:
                factor = A[r, col]
                if factor != 0:
                    A[r, :] = A[r, :] - factor * A[row, :]
                    b[r] = b[r] - factor * b[row]

        pivots.append(col)
        row += 1

    return A, b, pivots


def nonempty_intersection_rref(hyperplanes):
    m = len(hyperplanes)
    n = hyperplanes[0][0].shape[0]
    A = np.array([hyperplanes[i][0] for i in range(m)], dtype=object)
    b = np.array([hyperplanes[i][1] for i in range(m)], dtype=object)
    A_rref, b_rref, _ = rref(A, b)
    # inconsistency iff a zero row in A with nonzero b
    zero_row = (A_rref == 0).all(axis=1)
    bad = np.any(np.logical_and(zero_row, b_rref != 0))
    return not bad


def nullspace_basis_from_rref(A_rref, pivots, n):
    pivot_row_for_col = {p: i for i, p in enumerate(pivots)}
    free_cols = [j for j in range(n) if j not in pivot_row_for_col]
    k = len(free_cols)
    if k == 0:
        return np.zeros((n, 0), dtype=object)

    B = np.zeros((n, k), dtype=object)
    for idx, f in enumerate(free_cols):
        B[f, idx] = F(1, 1)
        for p, r in pivot_row_for_col.items():
            B[p, idx] = -A_rref[r, f]
    return B  # shape (n, k)


def particular_solution_from_rref(b_rref, pivots, n):
    x = np.zeros(n, dtype=object)
    for r, p in enumerate(pivots):
        x[p] = b_rref[r]
    return x


def _is_zero_vec(v):  # v: sequence of Fractions
    return all(x == 0 for x in v)


def _canonical_affine(alpha, c):
    # alpha: list[Fraction], c: Fraction
    if _is_zero_vec(alpha):
        return ("const", 0) if c == 0 else ("const", "empty")
    v = list(alpha) + [c]
    p = next(i for i, z in enumerate(v) if z != 0)
    s = v[p]
    v = [z / s for z in v]
    if v[p] < 0:
        v = [-z for z in v]
    return ("affine", tuple(v))


def _prepare_LI(hyperplanes, I):
    # Returns (empty, x0, B); B has shape (n, k) with dtype=object
    n = hyperplanes[0][0].shape[0]
    if not I:
        x0 = np.zeros(n, dtype=object)
        B = np.eye(n, dtype=object)
        return False, x0, B
    A = np.array([hyperplanes[i][0] for i in I], dtype=object)
    b = np.array([hyperplanes[i][1] for i in I], dtype=object)
    A_rref, b_rref, pivots = rref(A, b)
    m, d = A_rref.shape
    for r in range(m):
        if all(A_rref[r, c] == 0 for c in range(d)) and b_rref[r] != 0:
            return True, None, None
    x0 = particular_solution_from_rref(b_rref, pivots, n)
    B = nullspace_basis_from_rref(A_rref, pivots, n)
    if B.size == 0:
        B = np.zeros((n, 0), dtype=object)
    return False, x0, B


def _restrict_key(hyperplanes, x0, B, j):
    a, b = hyperplanes[j]
    if B.shape[1] == 0:
        # L_I is a singleton; restriction is 0 = c
        c = b - (a @ x0)
        return _canonical_affine([], c)
    alpha = (a @ B).tolist()
    c = b - (a @ x0)
    return _canonical_affine(alpha, c)


def _canonical_fullspace(h):
    # For I = ∅: canonicalise augmented vector (a, b)
    a, b = h
    v = list(a) + [b]
    if _is_zero_vec(v):
        return ("zero",)  # degenerate 0 = 0 on full space
    p = next(i for i, z in enumerate(v) if z != 0)
    s = v[p]
    v = [z / s for z in v]
    if v[p] < 0:
        v = [-z for z in v]
    return tuple(v)


# TODO: Return all duplicates instead of just checking uniqueness
def unique_in_J_early(
    j: int,
    I: list[int],
    J: list[int],
    hyperplanes: list[tuple],
):
    """
    Uniqueness check for index j inside L_I among indices J. If assume_distinct is
    True, assumes hyperplanes are distinct in the full space.
    Returns:
    - (is_empty, is_unique)
    - is_empty: whether L_I is empty
    - is_unique: whether h_j is unique in H_J when restricted to L_I
    """
    # Handle I = ∅ separately for speed
    if not I:
        key_j = _canonical_fullspace(hyperplanes[j])
        for j1 in J:
            if j1 == j:
                continue
            if _canonical_fullspace(hyperplanes[j1]) == key_j:
                return False, False
        return False, True

    empty, x0, B = _prepare_LI(hyperplanes, I)
    if empty:
        return True, None

    key_j = _restrict_key(hyperplanes, x0, B, j)
    for j1 in J:
        if j1 == j:
            continue
        if _restrict_key(hyperplanes, x0, B, j1) == key_j:
            return False, False
    return False, True


def empty(
    j: int,
    I: list[int],
    hyperplanes: list[tuple[np.ndarray, F]],
    inequalities: list[tuple[np.ndarray, F]],
    lp_solver: kFaceCDDBackend | None,
) -> bool:
    """Check if hyperplane at index j intersects W = ∩_{i in I} h_i."""
    if not inequalities:
        # No inequalities: just check intersection of hyperplanes
        h_j = hyperplanes[j]
        return nonempty_intersection_rref([hyperplanes[i] for i in I] + [h_j]) is False
    # With inequalities: check intersection of hyperplanes and inequalities
    lp_result = lp_solver.solve(eq_idx=I + [j], solver=LPSolverType.DUAL_SIMPLEX)
    return not lp_result["interior"]


counter = 0
max_depth = 0
avg_depth = 0


def delition_restriction(
    I: list[int],
    J: list[int],
    hyperplanes: list[tuple[np.ndarray, F]],
    inequalities: list[tuple[np.ndarray, F]],
    lp_solver: kFaceCDDBackend | None,
    depth: int = 0,
):
    """Perform deletion-restriction on hyperplanes with indices in I and J."""
    if not J:  # Whole space LI is one chamber
        global counter, max_depth, avg_depth
        counter += 1
        max_depth = max(max_depth, depth)
        avg_depth += depth
        if counter % 1000 == 0:
            print(f"Found {counter} chambers so far...")
        return 1

    j = J[-1]

    if inequalities:  # If there are inequalities, use CDD-based check
        is_empty = empty(j, I, hyperplanes, inequalities, lp_solver)
        if is_empty:
            return delition_restriction(
                I, J[:-1], hyperplanes, inequalities, lp_solver, depth + 1
            )

    is_empty, is_unique = unique_in_J_early(j, I, J, hyperplanes)
    if not is_empty and is_unique:
        return delition_restriction(
            I, J[:-1], hyperplanes, inequalities, lp_solver, depth + 1
        ) + delition_restriction(
            I + [j], J[:-1], hyperplanes, inequalities, lp_solver, depth + 1
        )

    return delition_restriction(
        I, J[:-1], hyperplanes, inequalities, lp_solver, depth + 1
    )


def number_of_regions(
    hyperplanes: list[tuple[np.ndarray, F]], inequalities: list[tuple[np.ndarray, F]]
):
    """Compute the number of regions of the arrangement of hyperplanes."""
    I: list[int] = []
    J = list(range(len(hyperplanes)))
    lp_solver = kFaceCDDBackend(hyperplanes, inequalities) if inequalities else None
    return delition_restriction(I, J, hyperplanes, inequalities, lp_solver)


n, r, use_epsilons = 1, 7, True
planes = get_planes(n, r, 0, use_epsilons=use_epsilons)
print(f"Number of planes for n={n}, r={r}: {sum(len(ks) for v, ks in planes)}")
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
print(f"Max depth: {max_depth}, Average depth: {avg_depth / counter:.2f}")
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
