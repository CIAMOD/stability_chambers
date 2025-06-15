import os
import tqdm
import json
from time import perf_counter


try:
    from src.tree import (
        TreeNode,
        compute_tree,
        load_tree,
        OUT_FOLDER as TREE_OUT_FOLDER,
    )
    from src.transformations import (
        generate_d_invariant_transformations,
        generate_d_invariant_transformations_no_pullback,
        basic_transformation,
    )
except ImportError:
    from tree import TreeNode, compute_tree, load_tree, OUT_FOLDER as TREE_OUT_FOLDER
    from transformations import (
        generate_d_invariant_transformations,
        generate_d_invariant_transformations_no_pullback,
        basic_transformation,
    )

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
            neighbors: set[TreeNode] = set()
            T0_generator = (
                generate_d_invariant_transformations(n, r, 0)
                if not asymmetric
                else generate_d_invariant_transformations_no_pullback(n, r, 0)
            )
            for bt in T0_generator:
                new_alpha, _ = basic_transformation(alpha_rep, 0, *bt)
                new_alpha[0] -= new_alpha[0, :, 0][:, None]
                new_centroid = new_alpha[0, :, 1:].flatten()
                new_node = root.classify(new_centroid)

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
    n, r = 3, 3
    _ = morph_info(n, r, asymmetric=False, verbose=True)


if __name__ == "__main__":
    # main()
    nrs = {
        # 1: [2, 3, 4, 5, 6, 7, 8],
        # 2: [2, 3, 4],
        # 3: [2, 3],
        4: [2],
        5: [2],
        6: [2],
    }
    for n, rs in nrs.items():
        for r in rs:
            _ = morph_info(n, r, asymmetric=False, verbose=True)
            _ = morph_info(n, r, asymmetric=True, verbose=True)
