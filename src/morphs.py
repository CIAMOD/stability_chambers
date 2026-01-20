import json
import os
from time import perf_counter

import tqdm

try:
    from src.transformations import (
        basic_transformation,
        generate_d_invariant_transformations,
        generate_d_invariant_transformations_no_pullback,
    )
    from src.tree import (
        OUT_FOLDER as TREE_OUT_FOLDER,
    )
    from src.tree import (
        TreeNode,
        compute_tree,
        load_tree,
    )
except ImportError:
    from transformations import (
        basic_transformation,
        generate_d_invariant_transformations,
        generate_d_invariant_transformations_no_pullback,
    )
    from tree import OUT_FOLDER as TREE_OUT_FOLDER
    from tree import TreeNode, compute_tree, load_tree

OUT_FOLDER = "data/morphs/"


def get_chamber_nodes(root: TreeNode) -> list[TreeNode]:
    """
    Traverse the tree and get all chambers (leaf nodes).

    Parameters
    ----------
    root : TreeNode
        The root of the tree.

    Returns
    -------
    list[TreeNode]
        A list of all leaf nodes in the tree.
    """
    chamber_nodes = []
    queue = [root]
    while queue:
        node = queue.pop(0)
        if len(node.children) == 0:
            chamber_nodes.append(node)
        queue.extend(node.children)
    return chamber_nodes


def get_morphs(
    root: TreeNode,
    chamber_nodes: list[TreeNode],
    n: int,
    r: int,
    asymmetric: bool = False,
) -> dict:
    """
    Get isomorphisim classes (connected components) and all their automorphisms.

    Parameters
    ----------
    root : TreeNode
        The root of the tree.
    chamber_nodes : list[TreeNode]
        A list of all leaf nodes in the tree.
    n : int
        The number of vertices in the graph.
    r : int
        The number of colors in the graph.

    Returns
    -------
    dict
        A dictionary containing all the connected components and their automorphisms.
    """
    graph_info = {
        "n": n,
        "r": r,
        "n_isomorphism_classes": 0,
        "isomorphism_classes": [],
    }

    # Get connected components
    visited: set[TreeNode] = set()
    for node in tqdm.tqdm(chamber_nodes):
        if node not in visited:
            connected_component = {
                "alpha_representative": [
                    str(row) for row in node.get_alpha_representative(n, r)
                ],
                "n_chambers": 0,
                "n_automorphisms": 0,
                "automorphisms": [],
            }
            alpha_rep = node.get_alpha_representative(n, r)[None, :, :]
            print("Alpha representative:\n", alpha_rep)
            neighbors: set[TreeNode] = set()
            T0_generator = (
                generate_d_invariant_transformations(n, r, 0)
                if not asymmetric
                else generate_d_invariant_transformations_no_pullback(n, r, 0)
            )
            for bt in T0_generator:
                print(f"\tApplying transformation: {bt}")
                new_alpha, _ = basic_transformation(alpha_rep, 0, *bt)
                new_alpha[0] -= new_alpha[0, :, 0][:, None]
                new_centroid = new_alpha[0, :, 1:].flatten()
                new_node = root.classify(new_centroid)
                print(f"\tResulting node: {new_node}")

                if new_node != node and new_node not in neighbors:
                    connected_component["n_chambers"] += 1
                    visited.add(new_node)
                    neighbors.add(new_node)
                elif new_node == node:
                    connected_component["n_automorphisms"] += 1
                    connected_component["automorphisms"].append(str(bt))

            visited.add(node)
            graph_info["isomorphism_classes"].append(connected_component)
            graph_info["n_isomorphism_classes"] += 1

    return graph_info


def morph_info(n: int, r: int, asymmetric: bool = False, verbose: bool = True) -> dict:
    """
    Get isomorphisim classes (connected components) and all their automorphisms.
    """
    if verbose:
        print("Calculating connected components for n =", n, "and r =", r)
    start_time = perf_counter()

    tree_filename = f"tree_n{n}_r{r}.json"
    tree_path = os.path.join(TREE_OUT_FOLDER, tree_filename)
    if os.path.exists(tree_path):
        if verbose:
            print("Loading precomputed tree!")
        root = load_tree(tree_filename)
    else:
        root = compute_tree(n, r, verbose=verbose)

    chamber_nodes = get_chamber_nodes(root)
    graph_info = get_morphs(root, chamber_nodes, n, r, asymmetric)

    if verbose:
        print(
            f"Found {graph_info['n_isomorphism_classes']} connected components in {perf_counter() - start_time:.2f} s"
        )
        print("Saving morph info...")

    start_save = perf_counter()
    filename = f"morph_info_n{n}_r{r}{'_asymmetric' if asymmetric else ''}.json"
    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    out_path = os.path.join(OUT_FOLDER, filename)
    with open(out_path, "w") as f:
        json.dump(graph_info, f, indent=4)

    if verbose:
        print(f"Saved morph info in {perf_counter() - start_save:.2f} s")

    return graph_info


def main():
    n, r = 2, 3
    _ = morph_info(n, r, asymmetric=False, verbose=True)


if __name__ == "__main__":
    main()
