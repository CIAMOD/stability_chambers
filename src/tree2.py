import numpy as np
import cProfile
from time import perf_counter
from scipy.spatial import ConvexHull
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from threading import Thread, Lock
import polytope as pc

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

    # Make it possible to pickle the object
    def __reduce__(self):
        return (Polytope, (self.A, self.b))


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

    # intersection.volume = ConvexHull(intersection.vertices).volume
    # complement.volume = polytope.volume - intersection.volume
    # pc.volume(intersection, nsamples=1000000)
    # pc.volume(complement, nsamples=1000000)
    # complement._set_volume(max(0.0, polytope.volume - intersection.volume))

    return intersection, complement, False


def get_best_split(
    polytope: Polytope,
    candidate_hyperplanes: list,
    depth: int = 0,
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
            if depth < 2:
                gini2 = estimate_entropy(polytope, hyp, nsamples=10000)
            else:
                gini2 = np.random.rand()
            # gini2 = np.random.rand()  # Placeholder for actual gini calculation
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


def get_best_split_paralellized(polytope, candidate_hyperplanes):
    """
    Get the hyperplane that best splits the polytope, the two resulting polytopes and the remaining candidate hyperplanes.
    """

    def evaluate_hyperplane(iH: int, hyp: tuple[np.array, int]):
        poly1, poly2, is_empty = cut_polytope_by_hyperplane(polytope, hyp)
        if not is_empty:
            # gini2 = poly1.volume * poly2.volume / polytope.volume**2
            gini2 = np.random.rand()  # Placeholder for actual gini calculation
            return (gini2, iH, hyp, poly1, poly2)
        else:
            return (0, iH, hyp, None, None)

    b_score = float("-inf")
    b_hyperplane = None
    b_polys = None
    b_iH = None
    new_candidate_hyperplanes = []

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(evaluate_hyperplane, i, hyp): i
            for i, hyp in enumerate(candidate_hyperplanes)
        }

        for future in as_completed(futures):
            gini2, iH, hyp, poly1, poly2 = future.result()
            if gini2 > b_score:
                b_score = gini2
                b_hyperplane = hyp
                b_polys = (poly1, poly2)
                b_iH = iH
            if poly1 is not None and poly2 is not None:
                new_candidate_hyperplanes.append(iH)

    if len(new_candidate_hyperplanes) == 0:
        return None, None, None

    # Remove best hyperplane from the list of candidate hyperplanes
    new_candidate_hyperplanes.remove(b_iH)

    new_candidate_hyperplanes = [
        candidate_hyperplanes[i] for i in new_candidate_hyperplanes
    ]

    return b_hyperplane, b_polys, new_candidate_hyperplanes


def get_best_split_paralellized2(polytope, candidate_hyperplanes):
    """
    Get the hyperplane that best splits the polytope, the two resulting polytopes and the remaining candidate hyperplanes.
    """
    b_score = float("-inf")
    b_hyperplane = None
    b_polys = None
    b_iH = None
    new_candidate_hyperplanes = []
    candidate_lock = threading.Lock()
    results_lock = threading.Lock()

    def evaluate_hyperplane(iH, hyp, results):
        poly1, poly2, is_empty = cut_polytope_by_hyperplane(polytope, hyp)
        if not is_empty:
            # gini2 = poly1.volume * poly2.volume / polytope.volume**2
            gini2 = np.random.rand()  # Placeholder for actual gini calculation
            with candidate_lock:
                new_candidate_hyperplanes.append(iH)
        else:
            gini2 = 0

        with results_lock:
            results.append((gini2, iH, hyp, poly1, poly2))

    threads = []
    results = []

    for i, hyp in enumerate(candidate_hyperplanes):
        thread = threading.Thread(target=evaluate_hyperplane, args=(i, hyp, results))
        threads.append(thread)
        thread.start()

    # Wait for all threads to finish
    for thread in threads:
        thread.join()

    # Evaluate the best result
    for gini2, iH, hyp, poly1, poly2 in results:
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


def get_best_split_paralellized3(polytope, candidate_hyperplanes, num_threads=2):
    """
    Get the hyperplane that best splits the polytope, the two resulting polytopes,
    and the remaining candidate hyperplanes using threading for parallel processing.
    """

    def process_partition(partition, results, lock):
        local_best_score = float("-inf")
        local_best_hyperplane = None
        local_best_polys = None
        local_best_iH = None
        local_valid_indices = []

        for iH, hyp in partition:
            poly1, poly2, is_empty = cut_polytope_by_hyperplane(polytope, hyp)
            if not is_empty:
                gini2 = np.random.rand()  # Placeholder for actual gini calculation
                local_valid_indices.append(iH)
            else:
                gini2 = 0

            if gini2 > local_best_score:
                local_best_score = gini2
                local_best_hyperplane = hyp
                local_best_polys = (poly1, poly2)
                local_best_iH = iH

        with lock:
            results.append(
                (
                    local_best_score,
                    local_best_hyperplane,
                    local_best_polys,
                    local_best_iH,
                    local_valid_indices,
                )
            )

    def split_list(lst, n):
        """Helper function to split a list into `n` approximately equal parts."""
        k, m = divmod(len(lst), n)
        return (lst[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n))

    # Split the candidate hyperplanes into parts for threading
    partitions = list(split_list(list(enumerate(candidate_hyperplanes)), num_threads))

    results = []
    lock = Lock()
    threads = []

    # Create and start threads
    for partition in partitions:
        thread = Thread(target=process_partition, args=(partition, results, lock))
        threads.append(thread)
        thread.start()

    # Wait for all threads to finish
    for thread in threads:
        thread.join()

    # Combine results to find the overall best hyperplane
    overall_best_score = float("-inf")
    overall_best_hyperplane = None
    overall_best_polys = None
    overall_best_iH = None
    valid_indices = []

    for score, hyperplane, polys, iH, indices in results:
        if score > overall_best_score:
            overall_best_score = score
            overall_best_hyperplane = hyperplane
            overall_best_polys = polys
            overall_best_iH = iH
        valid_indices.extend(indices)

    if len(valid_indices) == 0:
        return None, None, None

    # Remove best hyperplane from the list of candidate hyperplanes
    valid_indices.remove(overall_best_iH)

    new_candidate_hyperplanes = [candidate_hyperplanes[i] for i in valid_indices]

    return overall_best_hyperplane, overall_best_polys, new_candidate_hyperplanes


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
            node.polytope, node.candidate_hyperplanes, depth=node.depth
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
    simplex = Polytope(*simplex_inequalities)
    simplex.extreme()
    simplex.volume = ConvexHull(simplex.vertices).volume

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
    start = perf_counter()
    main()
    print(f"Elapsed time: {perf_counter() - start:.2f} s")

    # cProfile.run("main()", sort="cumtime")

    # Test parallelized version
    # n, r = 1, 8
    # simplex_inequalities = get_simplex_inequalities(n, r - 1)
    # simplex = Polytope(*simplex_inequalities)

    # planes, _, _ = get_planes(n, r, 0, use_epsilons=True)
    # candidate_hyperplanes = [(p[0], b) for p in planes for b in p[1]]

    # hyp, children, new_candidates = get_best_split_paralellized(
    #     simplex, candidate_hyperplanes
    # )

    # print(hyp)
    # print(children)
    # print(new_candidates)

    # Test estimate volume
    # n, r = 2, 7
    # simplex_inequalities = get_simplex_inequalities(n, r - 1)
    # simplex = Polytope(*simplex_inequalities)
    # start = perf_counter()
    # simplex.extreme()
    # print(f"Elapsed time: {perf_counter() - start:.2f} s")
    # start = perf_counter()
    # simplex.volume = ConvexHull(simplex.vertices).volume
    # print(f"Elapsed time: {perf_counter() - start:.2f} s")
    # print(simplex.volume)
    # start = perf_counter()
    # volume = estimate_volume(simplex, nsamples=10000000)
    # print(f"Elapsed time: {perf_counter() - start:.2f} s")
    # print(volume)
    # start = perf_counter()
    # volume = pc.volume(pc.Polytope(simplex.A, simplex.b), nsamples=1000000)
    # print(f"Elapsed time: {perf_counter() - start:.2f} s")
    # print(volume)
