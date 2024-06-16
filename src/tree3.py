import numpy as np
import cProfile
from time import perf_counter

try:
    from src.m_function import get_planes
except:
    from m_function import get_planes

from pypoman import compute_polytope_vertices
import numpy as np


class Polytope:
    def __init__(self, A: np.ndarray, b: np.array):
        self.A = A
        self.b = b
        self._vertices = None

    @property
    def vertices(self):
        if self._vertices is None:
            raise ValueError("Vertices not computed yet.")
        return self._vertices

    def extreme(self):
        self._vertices = compute_polytope_vertices(self.A, self.b)

    def intersect(self, other: "Polytope"):
        otherA = other.A
        otherb = other.b
        A = np.vstack((self.A, otherA))
        b = np.hstack((self.b, otherb))
        return Polytope(A, b)

    def add_halfspace(self, hyperplane: tuple[np.array, int]):
        A = np.vstack((self.A, hyperplane[0]))
        b = np.hstack((self.b, hyperplane[1]))
        return Polytope(A, b)

    def __repr__(self):
        return f"Polytope(A={self.A}, b={self.b})"


def get_simplex_inequalities(n: int, r: int):
    """
    Get the inequalities for the corner simplex in n dimensions.
    """

    A = np.zeros((n * (r + 1), n * r), dtype=int)
    b = np.zeros(n * (r + 1), dtype=int)

    for i in range(n):
        for j in range(r):
            A[i * (r + 1) + j, i * r + j] = -1
            A[i * (r + 1) + j + 1, i * r + j] = 1

    for i in range(n):
        b[i * (r + 1) : (i + 1) * (r + 1)] = 0
        b[i * (r + 1) + r] = 1

    return A, b


def is_degenerate(polytope: Polytope):
    if len(polytope.vertices) <= polytope.A.shape[1]:
        return True
    V = polytope.vertices
    V -= V[0]
    return np.linalg.matrix_rank(V) < polytope.A.shape[1]


def cut_polytope_by_hyperplane(
    polytope: Polytope, hyperplane: tuple[np.array, int]
) -> tuple[Polytope, Polytope, bool]:
    """
    Divide the region by the hyperplane. Return the two child polygons and whether the intersection is empty.
    """
    intersection = polytope.add_halfspace(hyperplane)
    intersection.extreme()
    if is_degenerate(intersection):
        return None, None, True

    hyperplane = (-hyperplane[0], -hyperplane[1])
    complement = polytope.add_halfspace(hyperplane)

    # REDUNDANT IF CHECKING IF INT VERTICES ARE SAME AS PARENT OR NONE?
    # ------
    complement.extreme()
    if is_degenerate(complement):
        return None, None, True
    # -------

    # pc.volume(intersection, nsamples=1000000)
    # pc.volume(complement, nsamples=1000000)
    # complement._set_volume(max(0.0, polytope.volume - intersection.volume))

    return intersection, complement, False


def main():
    n, r = 3, 3
    simplex_inequalities = get_simplex_inequalities(n, r - 1)
    # print("Simplex inequalities:")
    # print(simplex_inequalities)
    simplex = Polytope(*simplex_inequalities)

    planes, _, _ = get_planes(n, r, 0, use_epsilons=True)
    candidate_hyperplanes = [(p[0], b) for p in planes for b in p[1]]

    chambers: list[Polytope] = [simplex]
    for hyperplane in candidate_hyperplanes:
        new_chambers = []
        for chamber in chambers:
            intersection, complement, empty = cut_polytope_by_hyperplane(
                chamber, hyperplane
            )
            if not empty:
                new_chambers.append(intersection)
                new_chambers.append(complement)
            else:
                new_chambers.append(chamber)
        chambers = new_chambers

    print(len(chambers))


if __name__ == "__main__":

    # start = perf_counter()
    # main()
    # print(f"Elapsed time: {perf_counter() - start:.2f} s")

    cProfile.run("main()", sort="cumtime")
