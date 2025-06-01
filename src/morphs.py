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
        basic_transformation,
    )
except ImportError:
    from tree import TreeNode, compute_tree, load_tree, OUT_FOLDER as TREE_OUT_FOLDER
    from transformations import (
        generate_d_invariant_transformations,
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


def get_morphs(root: TreeNode, chamber_nodes: list[TreeNode], n: int, r: int) -> dict:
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
        "n_connected_components": 0,
        "connected_components": [],
    }

    # Get connected components
    visited: set[TreeNode] = set()
    for node in tqdm.tqdm(chamber_nodes):
        if node not in visited:
            connected_component = {
                "alpha_representative": [
                    str(row) for row in node.alpha_representative(n, r).round(4)
                ],
                "n_neighbors": 0,
                "n_automorphisms": 0,
                "automorphisms": [],
            }
            alpha_rep = node.alpha_representative(n, r)[None, :, :]
            neighbors: set[TreeNode] = set()
            for bt in generate_d_invariant_transformations(n, r, 0):
                new_alpha, _ = basic_transformation(alpha_rep, 0, *bt)
                new_alpha[0] -= new_alpha[0, :, 0][:, None]
                new_centroid = new_alpha[0, :, 1:].flatten()
                new_node = root.classify(new_centroid)

                if new_node != node and new_node not in neighbors:
                    connected_component["n_neighbors"] += 1
                    visited.add(new_node)
                    neighbors.add(new_node)
                elif new_node == node:
                    connected_component["n_automorphisms"] += 1
                    connected_component["automorphisms"].append(str(bt))

            visited.add(node)
            graph_info["connected_components"].append(connected_component)
            graph_info["n_connected_components"] += 1

    return graph_info


def morph_info(n: int, r: int, verbose: bool = True) -> dict:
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
    graph_info = get_morphs(root, chamber_nodes, n, r)

    if verbose:
        print(
            f"Found {graph_info['n_connected_components']} connected components in {perf_counter() - start_time:.2f} s"
        )
        print("Saving morph info...")

    start_save = perf_counter()
    filename = f"morph_info_n{n}_r{r}.json"
    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    out_path = os.path.join(OUT_FOLDER, filename)
    with open(out_path, "w") as f:
        json.dump(graph_info, f, indent=4)

    if verbose:
        print(f"Saved morph info in {perf_counter() - start_save:.2f} s")


def main():
    start = perf_counter()
    n, r = 6, 2
    print("Calculating connected components for n =", n, "and r =", r)
    root = compute_tree(n, r)
    # root = load_tree("data/tree_n5_r2.json")
    start_time = perf_counter()
    chamber_nodes = get_chamber_nodes(root)
    print(f"Got chamber nodes in {perf_counter() - start_time:.2f} s")
    start_time = perf_counter()
    graph_info = get_morphs(root, chamber_nodes, n, r)
    print(f"Explored morhps in {perf_counter() - start_time:.2f} s")

    filename = f"morph_info_n{n}_r{r}.json"
    with open("data/" + filename, "w") as f:
        json.dump(graph_info, f, indent=4)

    print(
        f"Found {graph_info['n_connected_components']} connected components in {perf_counter() - start:.2f} s"
    )


if __name__ == "__main__":
    main()
