import numpy as np
import polytope as pc


def get_simplex_vertices(n: int, r: int):
    """
    Get the vertices of the corner simplex in n dimensions.
    """

    A, b = get_inequalities(n, r)

    simplex = pc.Polytope(A, b)
    vertices = pc.extreme(simplex)

    return vertices.astype(int)


def get_inequalities(n: int, r: int):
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


# print(get_inequalities(2, 3))
vertices = get_simplex_vertices(2, 3)
# Sort lexicographically
vertices = vertices[np.lexsort(vertices.T)]
print(vertices)
