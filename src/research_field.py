import numpy as np
from itertools import combinations
from sympy import factorint
from utils import get_planes
from tree import get_simplex_inequalities


def bad_primes(planes: list):
    """
    1	Assemble the integer matrix whose rows
    2   Compute all non‑zero minors up to size d and all differences a_i - aj
    3   Form the set S of absolute values
    4   Compute the prime factors of each element of S
    5   Form the set P of all prime factors
    """

    # Step 1: Assemble the integer matrix whose rows are the planes
    A = np.array([p[0] for p in planes])

    # Step 2: Compute all non-zero minors up to size d and all differences a_i - aj
    minors = set()
    for i in range(1, min(A.shape) + 1):
        for comb_rows in combinations(range(A.shape[0]), i):
            for comb_cols in combinations(range(A.shape[1]), i):
                minor = np.linalg.det(A[np.ix_(comb_rows, comb_cols)])
                if minor != 0:
                    minors.add(abs(int(minor)))

    # Step 3: Form the set S of absolute values
    S = set(minors)

    # Step 4: Compute the prime factors of each element of S
    prime_factors = set()
    for s in S:
        factors = factorint(s)
        prime_factors.update(factors.keys())

    return prime_factors


def reduce_planes(planes: list, p: int):
    """
    Reduce the planes mod p, and form a set of distinct planes in F_p^n
    """
    reduced_planes = set()
    for plane in planes:
        reduced_plane = tuple((coeff % p for coeff in plane[0]))
        reduced_planes.add(reduced_plane)

    return reduced_planes


def xi(planes: list, p: int):
    """
    Compute the xi value for the planes mod p
    """
    reduced_planes = reduce_planes(planes, p)
    dim = len(planes[0][0])
    return p**dim - len(reduced_planes)


def interpolate_integer_polynomial(xi_values: list):
    """
    List of xi values for different primes.
    """


n, r = 1, 4
planes = get_planes(n, r, 0, use_epsilons=True)
sA, sb = get_simplex_inequalities(n, r - 1)  # n*r+1 inequalities

for i in range(len(sA)):
    planes.append((sA[i], [sb[i]]))

print(f"Planes: {planes}")

print(bad_primes(planes))

print(xi(planes, 5))
print(xi(planes, 11))
print(xi(planes, 13))
