# Simple, exact, compact check using Fractions and NumPy (dtype=object).
# It decides whether h_{j1} and h_{j2} induce the same affine hyperplane on W := ⋂_{i in I} h_i.

from time import perf_counter
from typing import List, Set, Tuple

import numpy as np
from cdd.gmp import LPSolverType

# from cfractions import Fraction as F
# from quicktions import Fraction as F
from gmpy2 import mpq as F

from src.cdd_backend import kFaceCDDBackend
from src.utils import get_planes
from src.whitney import (
    get_resonance_arrangement,
    get_simplex_inequalities,
    planes_intersect_interior_cdd,
)


def rref(A, b):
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
    return ("affine", tuple(z / v[p] for z in v))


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


def intersects_support(
    j: int,
    I: list[int],
    lp_solver: kFaceCDDBackend | None,
) -> bool:
    """Check if hyperplane at index j intersects W = ∩_{i in I} h_i inside the support inequalities."""
    lp_result = lp_solver.solve(eq_idx=I + [j], solver=LPSolverType.DUAL_SIMPLEX)
    return lp_result["interior"]


def _filter_unique_nonempty_J(
    I: list[int],
    J: list[int],
    hyperplanes: list[Tuple[np.ndarray, F]],
    inequalities: list[Tuple[np.ndarray, F]],
    lp_solver: kFaceCDDBackend | None,
) -> list[int]:
    """
    From the candidate index set J, remove:
      - any j with h_j ∩ W = ∅ (respecting inequalities if provided), and
      - any j whose restriction to L_I duplicates a previously seen restricted hyperplane.

    Order is preserved: first occurrence is kept.
    If L_I is detected empty by _prepare_LI, return J unchanged to preserve original control flow.
    """
    if not J:
        return J

    # Fast path when I = ∅
    if not I:
        seen: Set[Tuple] = set()
        filtered: List[int] = []
        for j in J:
            key = _canonical_fullspace(hyperplanes[j])
            if key in seen:
                continue
            seen.add(key)
            filtered.append(j)
        return filtered

    # Prepare coordinates on L_I for restricted keys
    # print(hyperplanes, I)
    li_empty, x0, B = _prepare_LI(hyperplanes, I)
    if li_empty:
        # Cannot form restricted keys; keep J as is and let recursion discard via original logic
        return J

    seen: Set[Tuple] = set()
    filtered: List[int] = []
    for j in J:
        key = _restrict_key(hyperplanes, x0, B, j)
        if key in seen:
            continue
        seen.add(key)
        if key == ("const", "empty"):
            continue
        if inequalities and not intersects_support(j, I, lp_solver):
            continue
        filtered.append(j)
    return filtered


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
    # print(f"Depth {depth}: I={I}, J={J}")
    J = _filter_unique_nonempty_J(I, J, hyperplanes, inequalities, lp_solver)

    if not J:  # Whole space LI is one chamber
        global counter, max_depth, avg_depth
        counter += 1
        max_depth = max(max_depth, depth)
        avg_depth += depth
        if counter % 1000 == 0:
            print(f"Found {counter} chambers so far...")
        return 1

    j = J[-1]
    c_del = delition_restriction(
        I, J[:-1], hyperplanes, inequalities, lp_solver, depth + 1
    )
    c_res = delition_restriction(
        I + [j], J[:-1], hyperplanes, inequalities, lp_solver, depth + 1
    )
    return c_del + c_res


def number_of_regions(
    hyperplanes: list[tuple[np.ndarray, F]],
    inequalities: list[tuple[np.ndarray, F]] = [],
    lp_solver: kFaceCDDBackend | None = None,
):
    """Compute the number of regions of the arrangement of hyperplanes."""
    I: list[int] = []
    J = list(range(len(hyperplanes)))
    print(type(hyperplanes[0][0]), type(hyperplanes[0][0][0]), type(hyperplanes[0][1]))
    return delition_restriction(I, J, hyperplanes, inequalities, lp_solver)


def moduli_chambers(n: int, r: int, use_epsilons: bool = True) -> int:
    """Compute the number of moduli chambers for given n and r."""
    planes = get_planes(n, r, 0, use_epsilons=use_epsilons)
    print(f"Number of planes for n={n}, r={r}: {sum(len(ks) for v, ks in planes)}")
    hyperplanes = [(v, k) for v, ks in planes for k in ks]
    inequalities = get_simplex_inequalities(n, r, use_epsilons=use_epsilons)
    lp_solver = kFaceCDDBackend(hyperplanes, inequalities)
    start = perf_counter()
    num_regions = number_of_regions(hyperplanes, inequalities, lp_solver)
    end = perf_counter()
    print(
        f"Number of regions for n={n}, r={r}: {num_regions}, computed in {end - start:.3f} seconds"
    )
    print(f"Max depth: {max_depth}, Average depth: {avg_depth / counter:.2f}")
    print(f"Total LP solves: {lp_solver.solve_count if lp_solver else 0}")
    return num_regions


def resonance_chambers(d: int) -> int:
    """Compute the number of chambers of the resonance arrangement in dimension d."""
    hyperplanes = get_resonance_arrangement(d)
    start = perf_counter()
    num_regions = number_of_regions(hyperplanes, [], None)
    end = perf_counter()
    print(
        f"Number of resonance chambers for d={d}: {num_regions}, computed in {end - start:.3f} seconds"
    )
    print(f"Max depth: {max_depth}, Average depth: {avg_depth / counter:.2f}")
    return num_regions


if __name__ == "__main__":
    resonance_chambers(5)
    # moduli_chambers(1, 7, use_epsilons=True)
