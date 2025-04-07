import numpy as np
from pypoman import compute_polytope_vertices

class Polytope:
    def __init__(self, A: np.ndarray, b: np.array):
        self.A = A
        self.b = b
        self._vertices: list[np.array] = None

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
        A = np.concatenate((self.A, hyperplane[0][None, :]), axis=0)
        b = np.concatenate((self.b, [hyperplane[1]]), axis=0)
        return Polytope(A, b)

    def is_degenerate(self) -> bool:
        if len(self.vertices) <= self.A.shape[1]:
            return True

        V = np.array(self.vertices)
        V -= V[0]
        return np.linalg.matrix_rank(V) < self.A.shape[1]

    def serialize(self):
        return self.A.tolist(), self.b.tolist(), [v.tolist() for v in self.vertices]

    @classmethod
    def deserialize(cls, data):
        A, b, vertices = data
        p = cls(np.array(A), np.array(b))
        p._vertices = [np.array(v) for v in vertices]
        return p

    def __repr__(self):
        return f"Polytope(A={self.A}, b={self.b})"


def cut_polytope_by_hyperplane(polytope: Polytope, hyperplane: tuple[np.ndarray, int]) -> tuple:
    """
    Split the polytope using the given hyperplane.
    
    Returns:
        tuple: (poly1, poly2, is_empty) where poly1 and poly2 are the two sub-polytopes,
                and is_empty is True if one of the intersections is degenerate.
    """
    intersection = polytope.add_halfspace(hyperplane)
    intersection.extreme()
    if intersection.is_degenerate():
        return None, None, True
    # Reverse the hyperplane to obtain the complement.
    hyperplane_rev = (-hyperplane[0], -hyperplane[1])
    complement = polytope.add_halfspace(hyperplane_rev)
    complement.extreme()
    if complement.is_degenerate():
        return None, None, True
    return intersection, complement, False

def estimate_volume(polytope: Polytope, nsamples: int = 1000000):
    """
    Estimate the volume of a polytope using Monte Carlo sampling.
    """

    # Find the bounding box of the polytope
    min_coords = np.min(polytope.vertices, axis=0)
    max_coords = np.max(polytope.vertices, axis=0)
    ranges = max_coords - min_coords

    # Generate random samples within the bounding box
    samples = np.random.rand(nsamples, polytope.A.shape[1]) * ranges + min_coords

    # Check how many samples are inside the polytope. (Ax <= b)
    n_inside = np.sum(np.all(polytope.A @ samples.T <= polytope.b[:, None], axis=0))

    # Estimate the volume of the polytope
    volume = n_inside / nsamples * np.prod(ranges)

    return volume


def estimate_entropy(
    polytope: Polytope, hyperplane: tuple[np.array, int], nsamples: int = 1000
):
    """
    Estimate the entropy of a polytope using Monte Carlo sampling.
    """
    vertices = np.array(polytope.vertices)

    # Generate random samples within the bounding box
    weights = np.random.random((nsamples, vertices.shape[0]))
    weights /= np.sum(weights, axis=1, keepdims=True)

    # Use isometric coordinates to generate samples in the polytope
    samples = weights @ vertices

    # Double check if all samples are truly inside polygon
    n_inside = np.sum(np.all(polytope.A @ samples.T <= polytope.b[:, None], axis=0))

    assert (
        nsamples == n_inside
    ), f"Some samples not in polygon, n_inside={n_inside}, nsamples={nsamples}, samples={samples}, vertices={polytope.vertices}, tv={compute_polytope_vertices(polytope.A, polytope.b)}"

    # Check how many samples are one one side of the hyperplane
    n_left = np.sum(samples @ hyperplane[0] <= hyperplane[1])

    # Estimate the entropy of the polytope
    gini2 = n_left * (nsamples - n_left) / nsamples**2

    return gini2