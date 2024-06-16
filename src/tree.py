import polytope as pc
import numpy as np
import cProfile
from pypoman import compute_polytope_vertices

try:
    from src.m_function import get_planes
except:
    from m_function import get_planes

ABS_TOL = 1e-10


class TreeNode:
    def __init__(
        self,
        polytope: pc.Polytope,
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

    def add_child(
        self,
        child_polytope: pc.Polytope,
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
            f"""TreeNode(depth={self.depth}, volume={self.polytope.volume:.5f},"""
            f"""is_leaf={len(self.children) == 0}, cut={self.cut})"""
        )


def get_best_split(
    polytope: pc.Polytope,
    candidate_hyperplanes: list,
    simplex_inequalities: tuple[np.ndarray, np.array],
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
        poly1, poly2, is_empty = cut_polytope_by_hyperplane(
            polytope, hyp, simplex_inequalities
        )

        # Split the poly using the intersection line
        if not is_empty:
            # Cutting the poly into two polygons
            # gini2 = poly1.volume * poly2.volume / polytope.volume**2
            gini2 = 1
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

    return pc.Polytope(A, b)


def cut_polytope_by_hyperplane(
    polytope: pc.Polytope,
    hyperplane: tuple[np.array, int],
    simplex_inequalities: tuple[np.ndarray, np.array],
) -> tuple[pc.Polytope, pc.Polytope, bool]:
    """
    Divide the region by the hyperplane. Return the two child polygons and whether the intersection is empty.
    """

    hyp_region = get_hyperplane_region(hyperplane, simplex_inequalities)
    intersection = pc.intersect(polytope, hyp_region)

    if intersection.A.shape[0] == 0:
        return None, None, True

    # pc.extreme(intersection)
    vertices = compute_polytope_vertices(intersection.A, intersection.b)

    if not vertices:
        return None, None, True

    # complement = polytope.diff(hyp_region)
    hyperplane = (-hyperplane[0], -hyperplane[1])
    hyp_region = get_hyperplane_region(hyperplane, simplex_inequalities)
    complement = pc.intersect(polytope, hyp_region)

    if complement.A.shape[0] == 0:
        return None, None, True

    # REDUNDANT  IF CHECKING IF INT VERTICES ARE SAME AS PARENT OR NONE
    # -------
    vertices = compute_polytope_vertices(complement.A, complement.b)
    if not vertices:
        return None, None, True
    # -------

    # pc.volume(intersection, nsamples=1000000)
    # pc.volume(complement, nsamples=1000000)
    # complement._set_volume(max(0.0, polytope.volume - intersection.volume))

    return intersection, complement, False


def build_tree(
    simplex: pc.Polytope,
    candidate_hyperplanes: list,
    simplex_inequalities: tuple[np.ndarray, np.array],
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
            node.polytope, node.candidate_hyperplanes, simplex_inequalities
        )

        if hyperplane is None:
            n_chambers += 1  # Count leaf nodes
            continue

        for poly in polys:
            child = node.add_child(poly, new_candidate_hyperplanes, hyperplane)
            queue.append(child)

    return root, n_chambers


def main():
    n, r = 1, 7
    simplex_inequalities = get_simplex_inequalities(n, r - 1)
    # print("Simplex inequalities:")
    # print(simplex_inequalities)
    simplex = pc.Polytope(*simplex_inequalities)

    planes, _, _ = get_planes(n, r, 0, use_epsilons=True)
    candidate_hyperplanes = [(p[0], b) for p in planes for b in p[1]]
    # print("Candidate hyperplanes:")
    # print(candidate_hyperplanes)

    root, n_chambers = build_tree(simplex, candidate_hyperplanes, simplex_inequalities)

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
    from time import perf_counter

    # start = perf_counter()
    # main()
    # print(f"Elapsed time: {perf_counter() - start:.2f} s")

    cProfile.run("main()", sort="cumtime")
