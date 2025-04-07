"""
Module: tree.py

This module implements functionality for constructing and handling a tree
structure from a simplex defined by a set of inequalities. Each leaf in the tree
represents a "chamber" (a region) in the decomposition of the simplex.

Classes:
    - TreeNode: Represents a node in the tree corresponding to a polytope region.

Functions:
    - get_best_split(polytope, candidate_hyperplanes): Selects the best hyperplane to split the polytope.
    - build_tree(simplex, candidate_hyperplanes): Recursively builds the tree (single-process).
    - worker(a_queue, u_queue): Worker function for multiprocessing tree building.
    - build_tree_mp(simplex, candidate_hyperplanes, num_workers): Multiprocessing version.
    - save_tree(root, filename): Save the tree structure to a JSON file.
    - load_tree(filename): Load a tree structure from a JSON file.
    - compute_tree(n, r, use_mp, num_workers): Convenience function to build (and save) the tree.
    - test_load_tree(n, r): Test consistency of saving and loading the tree.

Usage Example:
    from alpha_chamber.core.tree import compute_tree, load_tree
    root = compute_tree(n=2, r=3, use_mp=False)
    save_tree(root, "data/tree_n2_r3.json")
    loaded_root = load_tree("data/tree_n2_r3.json")
"""

import numpy as np
from time import perf_counter
import multiprocessing as mp
import ctypes
import json
import os

from alpha_chamber.utils import get_planes, get_simplex_inequalities
from alpha_chamber.core.polytope import Polytope, cut_polytope_by_hyperplane


class TreeNode:
    """Represents a node in the tree structure of a polytope decomposition.
    
    Each node corresponds to a polytope region in the chamber decomposition.
    Internal nodes are split by hyperplanes, while leaf nodes represent
    final chambers of the decomposition.
    
    Attributes:
        polytope: The polytope associated with this node.
        candidate_hyperplanes: List of potential hyperplanes for splitting.
        parent: Parent node in the tree structure.
        depth: Distance from the root node.
        children: List of child nodes resulting from polytope splits.
        cut_hyperplane: Hyperplane used to split this node's polytope.
        _centroid: Cached centroid of the polytope vertices.
        _alpha: Cached alpha representative.
    """
    def __init__(
        self,
        polytope: Polytope,
        candidate_hyperplanes: list,
        parent: "TreeNode" = None,
        depth: int = 0,
    ):
        """Initialize a TreeNode.
        
        Args:
            polytope: The polytope associated with this node.
            candidate_hyperplanes: List of hyperplanes that might split the polytope.
            parent: Parent node in the tree. None for the root node.
            depth: Distance from the root node.
        """
        self.polytope = polytope
        self.candidate_hyperplanes = candidate_hyperplanes
        self.parent = parent
        self.depth = depth

        self.children = []
        self.cut_hyperplane = None
        self._centroid = None
        self._alpha = None

    @property
    def centroid(self):
        """Computes and caches the centroid of the polytope vertices.
        
        Returns:
            numpy.ndarray: The centroid coordinates.
            
        Raises:
            AssertionError: If the polytope is not set.
        """
        if self._centroid is None:
            assert self.polytope is not None, f"Polytope not set."
            self._centroid = np.mean(self.polytope.vertices, axis=0)
        return self._centroid

    def alpha_representative(self, n: int, r: int):
        """Computes the alpha-representative of the polytope.
        
        Args:
            n: Number of points.
            r: Rank parameter.
            
        Returns:
            numpy.ndarray: The alpha representative matrix.
        """
        if self._alpha is None:
            alpha_eps = self.centroid.reshape(n, r - 1)
            alpha = np.hstack((np.zeros((n, 1)), alpha_eps))
            self._alpha = alpha
        return self._alpha

    def add_child(
        self,
        child_polytope: Polytope,
        candidate_hyperplanes: list,
    ):
        """Creates and adds a child node to this node.
        
        Args:
            child_polytope: The polytope of the child node.
            candidate_hyperplanes: List of hyperplanes for the child node.
            
        Returns:
            TreeNode: The newly created child node.
        """
        # Create a new TreeNode for the child and add it to this node's children
        child_node = TreeNode(
            child_polytope,
            candidate_hyperplanes,
            parent=self,
            depth=self.depth + 1,
        )
        self.children.append(child_node)
        return child_node

    def set_cut(self, hyperplane: tuple[np.array, int]):
        """Sets the hyperplane that cuts this node's polytope.
        
        Args:
            hyperplane: A tuple of (normal_vector, offset) defining the hyperplane.
        """
        self.cut_hyperplane = hyperplane

    def clean(self):
        """Cleans up unnecessary data after processing.
        
        Computes and caches the centroid, then clears polytope and candidate hyperplanes
        to reduce memory usage once the node structure is established.
        """
        self.centroid  # Compute and cache the centroid
        self._alpha = None
        self.polytope = None
        self.candidate_hyperplanes = None

    def classify(self, alpha: np.array):
        """Recursively classifies a point by determining which chamber contains it.
        
        Args:
            alpha: Point to classify, assumed to be contained in the polytope.
            
        Returns:
            TreeNode: The leaf node (chamber) containing the point.
        """
        if len(self.children) == 0:
            return self

        if alpha @ self.cut_hyperplane[0] <= self.cut_hyperplane[1]:
            return self.children[0].classify(alpha)
        else:
            return self.children[1].classify(alpha)

    def __repr__(self):
        """Returns a string representation of the TreeNode.
        
        Returns:
            str: Description of the node including depth, leaf status, and cut.
        """
        return (
            f"""TreeNode(depth={self.depth}, """
            f"""is_leaf={len(self.children) == 0}, """
            f"""cut={self.cut_hyperplane})"""
        )


def get_best_split(polytope: Polytope, candidate_hyperplanes: list) -> tuple:
    """Finds the best hyperplane to split a polytope from a list of candidates.
    This function evaluates each candidate hyperplane by cutting the polytope
    and calculating a score (currently using a random value). It selects the
    hyperplane with the highest score and returns it along with the resulting
    polytopes and an updated list of candidate hyperplanes.
    Args:
        polytope (Polytope): The polytope to be split.
        candidate_hyperplanes (list): List of potential hyperplanes for splitting.
    Returns:
        tuple: A tuple containing:
            - The best hyperplane found (tuple[np.array, int] or None if no valid split).
            - A tuple of two Polytopes resulting from the split (or None if no valid split).
            - A list of remaining candidate hyperplanes with the best one removed,
              or None if no valid split was found.
    Note:
        The current implementation uses a random score (gini2) for evaluation,
        which should be replaced with an actual evaluation metric.
    """
    b_score = float("-inf")
    b_hyperplane: tuple[np.array, int] = None
    b_polys = None
    b_iH = None
    new_candidate_hyperplanes = []

    for iH, hyp in enumerate(candidate_hyperplanes):
        poly1, poly2, is_empty = cut_polytope_by_hyperplane(polytope, hyp)

        # Split the poly using the intersection line
        if not is_empty:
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


def build_tree(simplex: Polytope, candidate_hyperplanes: list) -> tuple[TreeNode, int]:
    """Build a hyperplane arrangement tree from an initial simplex and candidate hyperplanes.
    This function constructs a binary tree representation of a hyperplane arrangement.
    It uses a breadth-first approach to recursively partition the initial simplex
    using the given candidate hyperplanes. Each internal node represents a
    polytope cut by a hyperplane, while leaf nodes represent chambers (regions)
    that cannot be further divided.
    Args:
        simplex: The initial polytope (typically a simplex) to be partitioned.
        candidate_hyperplanes: List of hyperplanes to use for partitioning.
    Returns:
        tuple: A tuple containing:
            - TreeNode: The root node of the constructed tree.
            - int: The number of chambers (leaf nodes) in the tree.
    Note:
        The function relies on the `get_best_split` function to determine the optimal
        hyperplane for splitting at each step, which is not shown in this code.
    """
    root = TreeNode(simplex, candidate_hyperplanes)
    queue = [root]

    n_chambers: int = 0

    while queue:
        node = queue.pop()

        hyperplane, polys, new_candidate_hyperplanes = get_best_split(
            node.polytope, node.candidate_hyperplanes
        )

        node.clean()

        if hyperplane is None:
            n_chambers += 1  # Count leaf nodes
            continue

        node.set_cut(hyperplane)

        for poly in polys:
            child = node.add_child(poly, new_candidate_hyperplanes)
            queue.append(child)

    return root, n_chambers


def worker(a_queue: mp.JoinableQueue, u_queue: mp.JoinableQueue):
    """Process polytope splitting tasks from a queue in a separate process.
    This worker function runs in an infinite loop, taking serialized polytopes and candidate
    hyperplanes from the assignment queue, processing them to find the best split, and 
    returning the results through the update queue. It's designed to be used with 
    multiprocessing to parallelize polytope splitting operations.
    Args:
        a_queue: A multiprocessing JoinableQueue that provides (node_id, serialized_polytope,
            serialized_candidate_hyperplanes) tuples as input.
        u_queue: A multiprocessing JoinableQueue where results will be put. Results are tuples of 
            (node_id, serialized_hyperplane, serialized_polytopes, serialized_new_candidate_hyperplanes).
            If no split is possible, the last three elements will be None.
    Note:
        This function never returns as it contains an infinite loop and should be run
        in a separate process.
    """
    while True:
        resource = a_queue.get()

        node_id, s_polytope, s_candidate_hyperplanes = resource

        # Deserialize polytope and candidate hyperplanes
        poly = Polytope.deserialize(s_polytope)
        cand_hyprs = [(np.array(h[0]), h[1]) for h in s_candidate_hyperplanes]

        hyperplane, polys, new_cand_hyprs = get_best_split(poly, cand_hyprs)

        if hyperplane is None:
            u_queue.put((node_id, None, None, None))
        else:
            # Serialize hyperplane, polys and new_cand_hyprs
            s_hyperplane = (hyperplane[0].tolist(), hyperplane[1])
            s_polys = [p.serialize() for p in polys]
            s_new_cand_hyprs = [(h[0].tolist(), h[1]) for h in new_cand_hyprs]

            u_queue.put((node_id, s_hyperplane, s_polys, s_new_cand_hyprs))

        a_queue.task_done()


def build_tree_mp(
    simplex: Polytope,
    candidate_hyperplanes: list,
    num_workers: int,
) -> tuple[TreeNode, int]:
    """
    Builds a tree representation of a hyperplane arrangement using multiprocessing.
    This function constructs a binary tree where each node represents a polytope in the
    arrangement. It uses parallel processing to accelerate the computation by distributing
    the workload across multiple worker processes.
    Args:
        simplex: The initial polytope (usually a simplex) that contains the entire arrangement.
        candidate_hyperplanes: List of hyperplanes to be used for partitioning the space.
            Each hyperplane is represented as a tuple (normal_vector, offset).
        num_workers: Number of parallel worker processes to use.
    Returns:
        tuple: A tuple containing:
            - The root node of the constructed tree.
            - The number of chambers (regions) in the hyperplane arrangement.
    Note:
        This function relies on a worker process (not shown here) that processes
        nodes from the attached queue and puts results in the unattached queue.
        Each node in the tree represents either an intermediate polytope or a chamber
        in the final arrangement.
    """

    root = TreeNode(simplex, candidate_hyperplanes)

    a_queue = mp.JoinableQueue()  # Queue for attached nodes
    u_queue = mp.JoinableQueue()  # Queue for unattached nodes

    # Start worker processes
    workers = []
    for _ in range(num_workers):
        p = mp.Process(target=worker, args=(a_queue, u_queue))
        p.start()
        workers.append(p)

    # First task is the root node
    a_queue.put(
        (
            id(root),
            root.polytope.serialize(),
            [(h[0].tolist(), h[1]) for h in root.candidate_hyperplanes],
        )
    )

    n_chambers: int = 0
    while (
        not a_queue._unfinished_tasks._semlock._is_zero()
        or not u_queue._unfinished_tasks._semlock._is_zero()
    ):
        resource = u_queue.get(block=True)

        node_id, s_hyperplane, s_polys, s_new_cand_hyprs = resource

        if s_hyperplane is None:
            n_chambers += 1
            u_queue.task_done()
            continue

        node = ctypes.cast(node_id, ctypes.py_object).value

        # Deserialize new candidate hyperplanes and hyperplane
        hyperplane = (np.array(s_hyperplane[0]), s_hyperplane[1])
        new_cand_hyprs = [(np.array(h[0]), h[1]) for h in s_new_cand_hyprs]

        node.set_cut(hyperplane)

        for s_poly in s_polys:
            poly = Polytope.deserialize(s_poly)
            child = node.add_child(poly, new_cand_hyprs)
            a_queue.put(
                (
                    id(child),
                    s_poly,
                    s_new_cand_hyprs,
                )
            )

        u_queue.task_done()

    # Kill worker processes
    for w in workers:
        w.terminate()

    return root, n_chambers


def save_tree(root: TreeNode, filename: str):
    """Save the tree structure to a JSON file with minimal information for alpha classification.
    This function traverses the tree structure starting from the root node and saves
    essential information about each node in a JSON format. It calculates tree statistics
    like number of nodes, leaves, maximum depth, and average depth.
    Args:
        root: The root node of the tree to be saved.
        filename: Path where the JSON file will be saved. Directories will be created
            if they don't exist.
    Note:
        The saved JSON structure includes:
        - n_leaves: Total number of leaf nodes
        - n_nodes: Total number of nodes in the tree
        - max_depth: Maximum depth of the tree
        - avg_depth: Average depth of all nodes
        - tree: List of node information including depth, cut hyperplane,
          parent index, and centroid
    If the destination file already exists, it will be overwritten.
    """
    tree_json = {
        "n_leaves": 0,
        "n_nodes": 0,
        "max_depth": 0,
        "avg_depth": 0,
        "tree": [],
    }

    queue = [root]
    while queue:
        node = queue.pop()
        node.index = len(tree_json["tree"])
        tree_json["tree"].append(
            {
                "depth": node.depth,
                "cut_hyperplane": (
                    str((node.cut_hyperplane[0].tolist(), node.cut_hyperplane[1]))
                    if node.cut_hyperplane is not None
                    else None
                ),
                "parent_idx": node.parent.index if node.parent is not None else None,
                "centroid": str(node.centroid.tolist()),
            }
        )
        tree_json["n_nodes"] += 1
        if len(node.children) == 0:
            tree_json["n_leaves"] += 1
        tree_json["max_depth"] = max(tree_json["max_depth"], node.depth)
        tree_json["avg_depth"] += node.depth
        queue.extend(node.children)

    tree_json["avg_depth"] = round(tree_json["avg_depth"] / tree_json["n_nodes"], 2)

    if os.path.exists(filename):
        os.remove(filename)
    
    # Ensure the directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    # Save the tree to a JSON file
    with open(filename, "w") as f:
        json.dump(tree_json, f, indent=4)
    print(f"Tree saved to: {filename}")


def load_tree(filename: str) -> TreeNode:
    """Load a tree structure from a JSON file.
    This function reconstructs a tree structure by reading node data from a JSON file.
    Each node in the tree contains information about its cut hyperplane, centroid, 
    and relationships to parent/child nodes.
    Args:
        filename: Path to the JSON file containing the tree structure data.
    Returns:
        The root node of the reconstructed tree structure.
    Note:
        The JSON file is expected to have a specific format with a 'tree' key
        containing an array of node objects. Each node should include 'depth',
        'cut_hyperplane', 'centroid', and 'parent_idx' fields.
    """
    with open(filename, "r") as f:
        tree_json = json.load(f)
    print(f"Tree loaded from: {filename}")

    nodes = [None] * len(tree_json["tree"])

    for i, node in enumerate(tree_json["tree"]):
        node["cut_hyperplane"] = (
            eval(node["cut_hyperplane"]) if node["cut_hyperplane"] is not None else None
        )
        node["centroid"] = eval(node["centroid"])
        nodes[i] = TreeNode(None, None, None, node["depth"])
        nodes[i].cut_hyperplane = (
            (
                np.array(node["cut_hyperplane"][0]),
                node["cut_hyperplane"][1],
            )
            if node["cut_hyperplane"] is not None
            else None
        )
        nodes[i]._centroid = np.array(node["centroid"])

        if node["parent_idx"] is not None:
            nodes[node["parent_idx"]].children.insert(0, nodes[i])
            nodes[i].parent = nodes[node["parent_idx"]]

    return nodes[0]


def compute_tree(n: int, r: int, use_mp: bool = False, num_workers: int = 8):
    """Compute the chamber decomposition tree for a given number of points and rank.

    This function builds a tree that represents the chamber decomposition of the
    simplex defined by the corner simplex inequalities for n points and (r-1) columns.
    The procedure is as follows:
      1. Compute the simplex inequalities for the corner simplex using `get_simplex_inequalities`.
      2. Initialize a Polytope from these inequalities and compute its vertices (via `extreme()`).
      3. Generate candidate hyperplanes that intersect the simplex using `get_planes` (with degree 0).
      4. Depending on the flag `use_mp`, build the tree using either a single-process
         approach (`build_tree`) or a multiprocessing approach (`build_tree_mp`) with the specified
         number of workers.
      5. Save the resulting tree structure as a JSON file in the "data" directory with the filename
         formatted as "tree_n{n}_r{r}.json".
      6. Print diagnostic messages showing the time taken for each major step and the total number of
         chambers (leaf nodes) found in the tree.

    Args:
        n (int): Number of points.
        r (int): Rank of the matrix.
        use_mp (bool, optional): If True, use multiprocessing for tree construction. Defaults to False.
        num_workers (int, optional): Number of worker processes to use when multiprocessing is enabled.
                                     Defaults to 8.

    Returns:
        TreeNode: The root node of the computed chamber decomposition tree.

    Side Effects:
        - Prints progress and timing information to the console.
        - Saves the computed tree to a JSON file in the "data" directory.
    """
    print(f"Computing tree for n={n}, r={r}")
    start = perf_counter()
    simplex_inequalities = get_simplex_inequalities(n, r - 1)
    simplex = Polytope(*simplex_inequalities)
    simplex.extreme()

    planes = get_planes(n, r, 0, use_epsilons=True)
    candidate_hyperplanes = [(p[0], b) for p in planes for b in p[1]]

    if use_mp:
        print(f"Using multiprocessing, num_workers={num_workers}")
        root, n_chambers = build_tree_mp(simplex, candidate_hyperplanes, num_workers)
    else:
        print("Using single process")
        root, n_chambers = build_tree(simplex, candidate_hyperplanes)

    start_save = perf_counter()
    save_tree(root, f"data/tree_n{n}_r{r}.json")
    print(f"Saved tree in {perf_counter() - start_save:.2f} s")

    print(f"Found {n_chambers} chambers in {perf_counter() - start:.2f} s")

    return root


def test_load_tree(n: int, r: int):
    """
    Compute, save, and then load a tree to verify consistency.
    """
    root = compute_tree(n, r, use_mp=False)
    filename = f"data/test_tree_n{n}_r{r}.json"
    save_tree(root, filename)
    root2 = load_tree(filename)
    queue = [(root, root2)]
    while queue:
        node1, node2 = queue.pop()
        if node1.cut_hyperplane is None or node2.cut_hyperplane is None:
            assert node1.cut_hyperplane is None and node2.cut_hyperplane is None, "Mismatch in cut hyperplane"
            continue
        assert np.allclose(node1.cut_hyperplane[0], node2.cut_hyperplane[0]), "Cut hyperplanes differ"
        queue.extend(zip(node1.children, node2.children))


if __name__ == "__main__":
    # Example: compute tree for n=2, r=3 and save it.
    n, r = 2, 3
    root = compute_tree(n, r, use_mp=False)
    filename = f"tree_n{n}_r{r}.json"
    save_tree(root, f"data/{filename}")

    # Optionally test multiple configurations.
    nrs = [(2, 7), (2, 4), (2, 3), (2, 2), (2, 2), (2, 2)]
    for n_val, r_val in enumerate(nrs, start=1):
        for r_val in range(r_val[0], r_val[1]+1):
            compute_tree(n_val, r_val, use_mp=False)
