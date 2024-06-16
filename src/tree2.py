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


class TreeNode:
    current_depth = 0

    def __init__(
        self,
        polytope: Polytope,
        candidate_hyperplanes: list,
        parent: "TreeNode" = None,
        cut: tuple[np.array, int] = None,
        depth: int = 0,
    ):
        self.polytope = polytope
        self.candidate_hyperplanes = candidate_hyperplanes
        self.parent = parent
        self.cut = cut
        self.children = []
        self.depth = depth

        if depth > TreeNode.current_depth:
            TreeNode.current_depth = depth
            # print(f"Current depth: {TreeNode.current_depth}")

    def add_child(
        self,
        child_polytope: Polytope,
        candidate_hyperplanes: list,
        cut: tuple[np.array, int],
    ):
        # Create a new TreeNode for the child and add it to this node's children
        child_node = TreeNode(
            child_polytope,
            candidate_hyperplanes,
            parent=self,
            cut=cut,
            depth=self.depth + 1,
        )
        self.children.append(child_node)
        return child_node

    def __repr__(self):
        # Basic representation for debugging purposes
        return (
            f"""TreeNode(depth={self.depth},"""
            f"""is_leaf={len(self.children) == 0}, cut={self.cut})"""
        )


def get_best_split(
    polytope: Polytope,
    candidate_hyperplanes: list,
):
    """
    Get the hyperplane that best splits the polytope, the two resulting polytopes and the remaining candidate hyperplanes.
    """
    b_score = float("-inf")
    b_hyperplane = None
    b_polys = None
    b_iH = None
    new_candidate_hyperplanes = []

    for iH, hyp in enumerate(candidate_hyperplanes):
        poly1, poly2, is_empty = cut_polytope_by_hyperplane(polytope, hyp)

        # Split the poly using the intersection line
        if not is_empty:
            # Cutting the poly into two polygons
            # gini2 = poly1.volume * poly2.volume / polytope.volume**2
            # gini2 = 1
            gini2 = np.random.rand()
            new_candidate_hyperplanes.append(iH)
        else:
            gini2 = 0

        if gini2 > b_score:
            b_score = gini2
            b_hyperplane = hyp
            b_polys = (poly1, poly2)
            b_iH = iH

    if len(new_candidate_hyperplanes) == 0:
        return None, None, None

    # Remove best hyperplane from the list of candidate hyperplanes
    new_candidate_hyperplanes.remove(b_iH)

    new_candidate_hyperplanes = [
        candidate_hyperplanes[i] for i in new_candidate_hyperplanes
    ]

    return b_hyperplane, b_polys, new_candidate_hyperplanes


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

    return Polytope(A, b)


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

    # REDUNDANT IF CHECKING IF INTERSECTION VERTICES ARE SAME AS PARENT OR NONE?
    # ------
    complement.extreme()
    if is_degenerate(complement):
        return None, None, True
    # -------

    # pc.volume(intersection, nsamples=1000000)
    # pc.volume(complement, nsamples=1000000)
    # complement._set_volume(max(0.0, polytope.volume - intersection.volume))

    return intersection, complement, False


def build_tree(
    simplex: Polytope,
    candidate_hyperplanes: list,
    max_depth: int = 100,
) -> tuple[TreeNode, int]:
    """
    Build a tree of polytopes by recursively splitting a polytope using hyperplanes.
    """
    root = TreeNode(simplex, candidate_hyperplanes)
    queue = [root]

    n_chambers: int = 0

    while queue:
        node = queue.pop(0)
        if node.depth >= max_depth:
            print("MAX DEPTH REACHED!")
            continue

        hyperplane, polys, new_candidate_hyperplanes = get_best_split(
            node.polytope, node.candidate_hyperplanes
        )

        if hyperplane is None:
            n_chambers += 1  # Count leaf nodes
            continue

        for poly in polys:
            child = node.add_child(poly, new_candidate_hyperplanes, hyperplane)
            queue.append(child)

    return root, n_chambers


def main():
    n, r = 3, 3
    simplex_inequalities = get_simplex_inequalities(n, r - 1)
    # print("Simplex inequalities:")
    # print(simplex_inequalities)
    simplex = Polytope(*simplex_inequalities)

    planes, _, _ = get_planes(n, r, 0, use_epsilons=True)
    candidate_hyperplanes = [(p[0], b) for p in planes for b in p[1]]
    # print("Candidate hyperplanes:")
    # print(candidate_hyperplanes)

    root, n_chambers = build_tree(simplex, candidate_hyperplanes)

    print(f"Number of chambers: {n_chambers}")

    # Traverse the tree
    # queue = [root]
    # while queue:
    #     node = queue.pop(0)
    #     print(node)
    #     queue.extend(node.children)

    # Find one leaf node
    # queue = [root]
    # while queue:
    #     node = queue.pop(0)
    #     if len(node.children) == 0:
    #         print(node)
    #         # Print all cut until root
    #         while node.parent is not None:
    #             print(node.cut)
    #             node = node.parent
    #         break
    #     queue.extend(node.children)


if __name__ == "__main__":

    # start = perf_counter()
    # main()
    # print(f"Elapsed time: {perf_counter() - start:.2f} s")

    cProfile.run("main()", sort="cumtime")
