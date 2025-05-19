import itertools
from utils import get_planes
from tree import get_simplex_inequalities
import numpy as np

n, r = 1, 6
planes = get_planes(n, r, 0, use_epsilons=True)
sA, sb = get_simplex_inequalities(n, r - 1)  # n*r+1 inequalities

for i in range(len(sA)):
    planes.append((sA[i], [sb[i]]))

dim = n * (r - 1)

print(f"Planes: {planes}")
print(f"dim: {dim}")


def N(q):
    tot = 0
    for v in itertools.product(range(q), repeat=dim):
        if all((np.dot(w, v) - b) % q for w, b in planes):
            tot += 1

    return tot


qs = np.array([7, 11, 13, 17, 19])
ns = np.array([N(q) for q in qs])

assert len(qs) == dim, "qs must have the same length as dim"

print(qs, ns)

A = np.array([[q ** (dim - i) for i in range(len(qs))] for q in qs])
B = np.array([n - q**dim for n, q in zip(ns, qs)])

print(A, B)

coeffs = np.linalg.solve(A, B).astype(int)

print(coeffs, abs(sum(coeffs)))
