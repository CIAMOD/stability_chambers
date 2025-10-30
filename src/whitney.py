"""Building a lattice."""

import math
from fractions import Fraction as F
from itertools import combinations
from time import perf_counter

import cdd.gmp as cdd
import numpy as np
from gurobipy import GRB, Model

from src.utils import get_plane_intercept_bounds, get_planes


def planes_intersect_interior(
    hyperplanes: list[tuple[np.ndarray, float]],
    inequalities: list[tuple[np.ndarray, float]],
) -> dict:
    """
    hyperplanes: list of (a, b) with a: np.ndarray shape (d,), b: float -> a·x = b
    inequalities: list of (g, h) with g: np.ndarray shape (d,), h: float -> g·x <= h
    Returns dict with keys:
        feasible: bool                     # Ax = b intersects the polytope
        interior: bool                     # intersection contains a point in the (open) interior
        x: np.ndarray | None               # witness point when feasible (boundary if interior=False)
        t_opt: float | None                # interior margin (strictness); >0 means interior
    """
    lp_model = Model()
    dim = len(hyperplanes[0][0])  # dimension of ambient space
    lp_model.Params.OutputFlag = 0
    x = lp_model.addVars(dim, lb=-GRB.INFINITY, ub=GRB.INFINITY, name="x")
    t = lp_model.addVar(lb=0.0, name="t")

    for a, b in hyperplanes:
        lp_model.addConstr(sum(float(a[j]) * x[j] for j in range(dim)) == float(b))
    for g, h in inequalities:
        lp_model.addConstr(sum(float(g[j]) * x[j] for j in range(dim)) <= float(h) - t)

    lp_model.setObjective(t, GRB.MAXIMIZE)
    lp_model.optimize()

    if lp_model.status != GRB.OPTIMAL:
        return dict(feasible=False, interior=False, x=None, t_opt=None)

    t_opt = t.X
    xv = np.array([x[j].X for j in range(dim)], dtype=float)

    # If t_opt > 0, the point satisfies all g·x < h (strict), hence lies in the interior.
    interior = t_opt > 0.0 + 1e-9
    return dict(feasible=True, interior=interior, x=xv, t_opt=t_opt)


def planes_intersect_interior_cdd(
    hyperplanes: list[tuple[np.ndarray, float]],
    inequalities: list[tuple[np.ndarray, float]] | None = None,
) -> dict:
    """
    hyperplanes: [(a, b)]  with a in R^d, b scalar, meaning a·x = b
    inequalities: [(g, h)] with g in R^d, h scalar, meaning g·x <= h
    Returns:
        feasible: bool
        interior: bool
        x: np.ndarray | None         # primal solution as floats
        t_opt: Fraction | None       # exact margin (None if no inequalities)
    """
    if not hyperplanes:
        raise ValueError("At least one hyperplane is required.")

    d = len(hyperplanes[0][0])
    if inequalities is None:
        inequalities = []

    def Q(x):  # exact rationals
        return F(x).limit_denominator()

    if len(inequalities) == 0:
        # Mode A: feasibility of intersection in R^d, no t variable
        rows = []
        for a, b in hyperplanes:
            if len(a) != d:
                raise ValueError("Dimension mismatch in hyperplanes.")
            rows.append([Q(b)] + [-Q(a[i]) for i in range(d)])

        mat = cdd.matrix_from_array(
            rows,
            lin_set=set(range(len(rows))),  # all rows are equalities
            rep_type=cdd.RepType.INEQUALITY,
            obj_type=cdd.LPObjType.MAX,
            obj_func=[Q(0)] * d,  # arbitrary zero objective
        )
        lp = cdd.linprog_from_matrix(mat)
        cdd.linprog_solve(lp, solver=cdd.LPSolverType.DUAL_SIMPLEX)
        if lp.status != cdd.LPStatusType.OPTIMAL:
            return dict(feasible=False, interior=False, x=None, t_opt=None)
        x = np.array([float(lp.primal_solution[i]) for i in range(d)], dtype=float)
        return dict(feasible=True, interior=False, x=x, t_opt=None)

    # Mode B: interior test with margin t
    rows = []

    # g·x + t <= h  ⇔  h − g·x − t ≥ 0
    for g, h in inequalities:
        if len(g) != d:
            raise ValueError("Dimension mismatch in inequalities.")
        rows.append([Q(h)] + [-Q(g[i]) for i in range(d)] + [Q(-1)])

    # bound variable t with K=1
    K = Q(1)
    rows.append([K] + [Q(0)] * d + [Q(-1)])  # t <= K  ⇔  K - t >= 0

    # a·x = b  ⇔  b − a·x ≥ 0 and ≤ 0 (mark as linear)
    lin_start = len(rows)
    for a, b in hyperplanes:
        if len(a) != d:
            raise ValueError("Dimension mismatch in hyperplanes.")
        rows.append([Q(b)] + [-Q(a[i]) for i in range(d)] + [Q(0)])
    lin_idx = set(range(lin_start, len(rows)))  # only hyperplanes are equalities

    mat = cdd.matrix_from_array(
        rows,
        lin_set=lin_idx,
        rep_type=cdd.RepType.INEQUALITY,
        obj_type=cdd.LPObjType.MAX,
        obj_func=[Q(0)] * (d + 1) + [Q(1)],  # maximise t
    )

    lp = cdd.linprog_from_matrix(mat)
    cdd.linprog_solve(lp, solver=cdd.LPSolverType.DUAL_SIMPLEX)

    if lp.status != cdd.LPStatusType.OPTIMAL:
        return dict(feasible=False, interior=False, x=None, t_opt=None)

    x = np.array([float(lp.primal_solution[i]) for i in range(d)], dtype=float)
    t_opt = lp.obj_value
    interior = t_opt > Q(0)
    return dict(feasible=True, interior=interior, x=x, t_opt=t_opt)


CHAMBERS = {
    1: {2: 1, 3: 2, 4: 4, 5: 14, 6: 80, 7: 1296, 8: ">76703", 9: ">5315121"},
    2: {2: 2, 3: 12, 4: 640, 5: 4748330},
    3: {2: 5, 3: 720, 4: ">1984886"},
    4: {2: 24, 3: 4868610},
    5: {2: 409},
    6: {2: 31916},
    7: {2: 10834621},
}


def get_simplex_inequalities(
    n: int, r: int, use_epsilons=False
) -> list[tuple[tuple[int, ...], int]]:
    """Get inequalities for product of n simplices of dimension r.
    If use_epsilons is True, the dimension is reduced by n.
    """
    if use_epsilons:
        r -= 1
    A = np.zeros((n * (r + 1), n * r), dtype=int)
    b = np.zeros(n * (r + 1), dtype=int)
    for i in range(n):
        for j in range(r):
            A[i * (r + 1) + j, i * r + j] = -1
            A[i * (r + 1) + j + 1, i * r + j] = 1
    for i in range(n):
        b[i * (r + 1) : (i + 1) * (r + 1)] = 0
        b[i * (r + 1) + r] = 1

    planes = [(tuple(A[i]), b[i]) for i in range(A.shape[0])]
    return planes


def nonempty_intersection(B: list[tuple[tuple[int, ...], int]]) -> tuple[bool, int]:
    """
    arrangement: set of hyperplanes each represented as a tuple (v, k) where
        v is a tuple of integers (coefficients),
        k is an integer (bias).
    Returns (has_solution, dimension) where:
        - has_solution is True if the system has a solution, False otherwise.
        - dimension is the dimension of the solution space (number of free variables)
          when has_solution is True, or -1 when the system is inconsistent.
    """
    assert len(B) > 0, "At least one hyperplane is required"

    # build augmented matrix with Fractions
    A = [[F(ai) for ai in h[0]] + [F(h[1])] for h in B]
    m, d = len(A), len(A[0]) - 1  # m equations, d variables

    # Gaussian elimination (reduced row echelon form)
    row = 0
    for col in range(d):
        pivot = next((r for r in range(row, m) if A[r][col] != 0), None)
        if pivot is None:
            continue
        # swap
        A[row], A[pivot] = A[pivot], A[row]
        # normalize pivot row
        pivval = A[row][col]
        A[row] = [val / pivval for val in A[row]]
        # eliminate other rows
        for r in range(m):
            if r != row and A[r][col] != 0:
                factor = A[r][col]
                A[r] = [rv - factor * pv for rv, pv in zip(A[r], A[row])]
        row += 1

    # Print base
    # for r in range(m):
    #     print(A[r])
    print("# elements in base:", row)

    rank = row  # number of pivots = rank of coefficient matrix

    # check for inconsistency: [0...0 | nonzero]
    for r in range(m):
        if all(val == 0 for val in A[r][:-1]) and A[r][-1] != 0:
            return False, -1

    # dimension of solution space = number of variables - rank
    return True, d - rank


def get_resonance_arrangement(d: int) -> list[tuple]:
    """Get resonance arrangement in dimension d.
        Equivalently, for d ≥ 1 the resonance arrangement is
    Rd := {{c1x1+c2x2+· · ·+cdxd = 0} with ci ∈ {0, 1} and not all ci are zero}
    """
    if d < 1:
        raise ValueError("Dimension must be at least 1")
    hyperplanes = []
    for i in range(1, 2**d):
        coeffs = [(1 if (i & (1 << j)) else 0) for j in range(d)]
        hyperplanes.append((np.array(coeffs), 0))
    return hyperplanes


def get_lattice(hyperplanes: list[tuple[np.ndarray, int]]):
    """Build the intersection lattice of the given hyperplanes."""
    d = len(hyperplanes[0][0])  # dimension of ambient space
    lattice = {}
    bounded_regions = 1  # empty subset
    unbounded_regions = (-1) ** d  # empty subset
    for i in range(1, len(hyperplanes) + 1):
        print(f"Checking subsets of size {i}...")
        lattice[i] = {"normal": [], "degenerate": []}
        for subset in combinations(range(len(hyperplanes)), i):
            B = [hyperplanes[j] for j in subset]
            has_sol, dim = nonempty_intersection(B)
            if has_sol:
                # Use whitney's theorem to count bounded/unbounded regions
                bounded_regions += (-1) ** i
                unbounded_regions += (-1) ** (i + dim)

                if dim != d - i:
                    assert dim > d - i, (
                        f"{i} hyperplanes of dimension {d - 1} at least intersect in dimension {d - i}"
                    )
                    lattice[i]["degenerate"].append(B)
                else:
                    lattice[i]["normal"].append(B)

    return lattice, bounded_regions, unbounded_regions


def intersect_in_simplex_javi(
    h1: tuple[np.ndarray, int],
    h2: tuple[np.ndarray, int],
    n: int,
    r: int,
    use_epsilons=False,
) -> bool:
    """
    Check wether the intersection of two hyperplanes h1 and h2 also intersects
    the simplex.
    """
    w1 = h1[0].reshape(n, r if not use_epsilons else r - 1)
    w2 = h2[0].reshape(n, r if not use_epsilons else r - 1)
    upper, lower = get_plane_intercept_bounds(w1 - w2)
    return lower <= h1[1] - h2[1] <= upper


def explore_intersections(
    hyperplanes: list[tuple[np.ndarray, int]], n: int, r: int, use_epsilons=False
):
    """Explore intersections of hyperplanes in the simplex."""
    simplex_inequalities = get_simplex_inequalities(n, r, use_epsilons)
    intersections_found = 0
    for i, h1 in enumerate(hyperplanes):
        for j in range(i + 1, len(hyperplanes)):
            h2 = hyperplanes[j]
            # if intersect_in_simplex_javi(h1, h2, n, r, use_epsilons):
            #     print(f"Hyperplanes {h1} and {h2} intersect in the simplex.")
            lp_result = planes_intersect_interior([h1, h2], simplex_inequalities)
            if lp_result["feasible"]:
                if lp_result["interior"]:
                    # print(
                    #     f"Hyperplanes {h1} and {h2} intersect in the interior of the simplex."
                    # )
                    intersections_found += 1
                # else:
                #     print(
                #         f"Hyperplanes {h1} and {h2} intersect on the boundary of the simplex."
                #     )
    print(
        f"Total intersections found in the interior: {intersections_found}/{math.comb(len(hyperplanes), 2)}"
    )


def main():
    n, r = 1, 4
    planes = get_planes(n, r, 0, use_epsilons=False)
    hyperplanes = [(v, k) for v, ks in planes for k in ks if v[0] % r == 1]
    print("Hyperplanes:")
    for hp in hyperplanes:
        print(hp)
    print(f"Total hyperplanes with r'={1}: {len(hyperplanes)}")
    # Find a base for hyperplanes
    nonempty_intersection(hyperplanes)
    input("Press Enter to continue...")

    # print planes by r'
    planes_rp = {}
    for v, k in hyperplanes:
        rp = v[0] % r
        if rp not in planes_rp:
            planes_rp[rp] = []
        planes_rp[rp].append((v, k))
    for rp, pls in planes_rp.items():
        print(f"r'={rp}: {len(pls)} planes")
        for p in pls:
            print(f"  {p}")

    input("Press Enter to continue...")

    lattice, bounded_regions, unbounded_regions = get_lattice(hyperplanes)

    d = len(hyperplanes[0][0])  # dimension of ambient space

    print(f"Dimension of ambient space: {d}")
    print(f"Total hyperplanes: {len(hyperplanes)}")
    print(hyperplanes)

    # print("Real Regions:", CHAMBERS[n][r] if r in CHAMBERS[n] else "?")
    print("Bounded Regions:", abs(bounded_regions))
    print("Unbounded Regions:", abs(unbounded_regions))
    print(
        "Max Bounded regions:",
        abs(
            1 + sum((-1) ** k * math.comb(len(hyperplanes), k) for k in range(1, d + 1))
        ),
    )
    print(
        "Max Unbounded regions:",
        sum(math.comb(len(hyperplanes), k) for k in range(d + 1)),
    )

    for k, Bs in lattice.items():
        print(f"Size {k}:")
        print(f" Possible intersections: {math.comb(len(hyperplanes), k)}")
        n_breaks = len(Bs["degenerate"])
        print(f" Intersections found: {n_breaks + len(Bs['normal'])}")
        for B in Bs["normal"]:
            print(f"  {B}")
        print(f" Breaks: {n_breaks}")
        for B in Bs["degenerate"]:
            print(f"  {B}")

        input("Press Enter to continue...")
        print()


if __name__ == "__main__":
    # main()
    n, r, use_epsilons = 1, 8, False
    planes = get_planes(n, r, 0, use_epsilons=use_epsilons)
    hyperplanes = [(v, k) for v, ks in planes for k in ks]
    print(f"Total hyperplanes: {len(hyperplanes)}")
    start = perf_counter()
    explore_intersections(hyperplanes, n, r, use_epsilons)
    end = perf_counter()
    print(f"Time taken: {end - start:.2f} seconds")
