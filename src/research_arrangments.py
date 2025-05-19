from utils import get_planes
from itertools import combinations, product
import numpy as np
from tree import get_simplex_inequalities
import math


def chambers(n: int, r: int) -> int:
    planes = get_planes(n, r, 0, use_epsilons=True)
    print(f"Planes: {planes}")
    sA, sb = get_simplex_inequalities(n, r - 1)  # n*r+1 inequalities
    print(f"A: {sA}")
    print(f"b: {sb}")

    for i in range(len(sA)):
        planes.append((sA[i], [sb[i]]))

    dim = n * (r - 1)

    n_chambers = (-1) ** dim  # Start counting the empty subset

    for i in range(1, len(planes) + 1):
        for comb in combinations(planes, i):
            A = np.array([p[0] for p in comb])
            for b in product(*[p[1] for p in comb]):
                b = np.array(b)

                rank_A = np.linalg.matrix_rank(A, tol=1e-10)
                rank_Ab = np.linalg.matrix_rank(np.column_stack((A, b)), tol=1e-10)

                if rank_A == rank_Ab:
                    print("Non-empty subset found, rank_A = ", rank_A)
                    print(f"A: {A}")
                    print(f"b: {b}")
                    n_chambers += (-1) ** i
                else:
                    print("Empty subset found, rank_A = ", rank_A)

    return abs(n_chambers)


print(chambers(1, 4))
