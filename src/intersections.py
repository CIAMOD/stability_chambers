from scipy.spatial import ConvexHull, HalfspaceIntersection
import polytope as pc
import numpy as np
import itertools

try:
    from m_function import get_planes
except:
    from src.m_function import get_planes


def get_simplex_vertices(n: int, r: int):
    """
    Get the vertices of the corner simplex.
    """
    rs = np.array([np.array([0] * (r - i) + [1] * i) for i in range(r + 1)])
    vertices = np.array(list(itertools.product(rs, repeat=n)))

    return vertices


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


def get_hyperplane_region(
    hyperplane: tuple[np.array, int],
    simplex_inequalities: tuple[np.ndarray, np.array],
):
    """
    Get the region of the hyperplane in the simplex.
    """

    A, b = simplex_inequalities
    A = np.vstack((A, hyperplane[0]))
    b = np.hstack((b, hyperplane[1]))

    return pc.Polytope(A, b)


def divide(
    region: pc.Polytope,
    hyperplane: tuple[np.array, int],
    simplex_inequalities: tuple[np.ndarray, np.array],
) -> tuple[pc.Polytope, pc.Polytope]:
    """
    Divide the region by the hyperplane.
    """

    hyp_region = get_hyperplane_region(hyperplane, simplex_inequalities)
    intersection = pc.intersect(region, hyp_region)
    complement = region.diff(hyp_region)

    pc.volume(intersection, nsamples=10000)
    pc.volume(complement, nsamples=10000)
    pc.extreme(intersection)
    pc.extreme(complement)

    return intersection, complement


# verices = get_simplex_vertices(2, 1)
# print(verices)
# print(len(verices))

n = 2
r = 4
A, b = get_simplex_inequalities(n, r)

p = pc.Polytope(A, b)

print("Vertices:")
print(pc.extreme(p))
print("Simplex volume:")
print(p.volume)
print(pc.volume(p, nsamples=10000))

# hyp = (np.array([-2, 1]), 0)
hyp = (np.array([-2, -2, 2, 2, 2, 2, -2, -2]), 0)

region = get_hyperplane_region(hyp, (A, b))
print(pc.extreme(region))

intersection, complement = divide(p, hyp, (A, b))

print("Intersection:")
print("Vertices:")
print(intersection.vertices)
print("Volume:")
print(intersection.volume)

print("Complement:")
print("Vertices:")
print(complement.vertices)
print("Volume:")
print(complement.volume)

# halfspaces = np.hstack((A, -b[:, None]))
# print("Inequalities:")
# print(halfspaces)

# interior_point = np.mean(verices, axis=0).reshape(-1)
# hs = HalfspaceIntersection(halfspaces, np.array([0.2, 0.3, 0.2, 0.3]), incremental=True)

# print("Intersections:")
# print(hs.intersections.round(3))
# print(len(hs.intersections), " = ", (r + 1) ** n)

# # new_halfspace = np.array([[-1, 0, 0.3]])
# new_halfspace = np.array([[1, -1, 0]])

# hs.add_halfspaces(new_halfspace, False)

# print(hs.intersections)
