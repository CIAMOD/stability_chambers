import os
import tqdm
import json
from time import perf_counter
import cProfile


try:
    from src.tree import TreeNode, compute_tree, load_tree
    from src.transformations import (
        generate_d0_invariant_transformations,
        basic_transformation,
    )
except ImportError:
    from tree import TreeNode, compute_tree, load_tree
    from transformations import (
        generate_d0_invariant_transformations,
        basic_transformation,
    )


def get_chambers_nodes(root: TreeNode) -> list[TreeNode]:
    """
    Traverse the tree and get all chambers and its representative alpha.
    """
    # Traverse tree and count number of nodes and leaf nodes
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
    Get conected components, automorphisms and other information.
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
            for bt in generate_d0_invariant_transformations(n, r):
                new_alpha, new_d = basic_transformation(alpha_rep, 0, *bt)
                new_alpha[0] -= new_alpha[0, :, 0][:, None]
                assert new_d == 0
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


def morph_info(n: int, r: int, use_mp: bool, num_workers: int) -> dict:
    print("Calculating connected components for n =", n, "and r =", r)
    start_time = perf_counter()

    if os.path.exists(f"data/tree_n{n}_r{r}.json"):
        print("Using precomputed tree!")
        root = load_tree(f"data/tree_n{n}_r{r}.json")
    else:
        root = compute_tree(n, r, use_mp, num_workers)
    chamber_nodes = get_chambers_nodes(root)

    graph_info = get_morphs(root, chamber_nodes, n, r)

    start_save = perf_counter()
    filename = f"morph_info_n{n}_r{r}.json"
    with open("data/" + filename, "w") as f:
        json.dump(graph_info, f, indent=4)
    print(f"Saved morph info in {perf_counter() - start_save:.2f} s")

    print(
        f"Found {graph_info['n_connected_components']} connected components in {perf_counter() - start_time:.2f} s"
    )


def main():
    start = perf_counter()
    n, r = 6, 2
    print("Calculating connected components for n =", n, "and r =", r)
    root = compute_tree(n, r)
    # root = load_tree("data/tree_n5_r2.json")
    start_time = perf_counter()
    chamber_nodes = get_chambers_nodes(root)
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
    # cProfile.run("main()", sort="cumulative")
    # n, r = 6, 2
    # root = compute_tree(n, r)
    # chamber_nodes = get_chambers_nodes(root)
    # # print([node.alpha_representative(n, r) for node in chamber_nodes])
    # graph_info = get_morphs(root, chamber_nodes, n, r)
    # print(
    #     graph_info["n_connected_components"],
    #     len(graph_info["connected_components"][0]["automorphisms"]),
    #     len(graph_info["connected_components"][1]["automorphisms"]),
    # )
    # from pprint import pprint

    # pprint(graph_info, sort_dicts=False)

    # import numpy as np

    # alpha = np.array([[0.0, 0.75], [0.0, 0.25], [0.0, 0.25]])
    # bt = ((0, 1, 2), -1, (0, 1, 1))

    # new_alpha, new_d = basic_transformation(alpha[np.newaxis, :], 0, *bt)
    # new_alpha[0] -= new_alpha[0, :, 0][:, None]

    # print(new_alpha, new_d)

    # print(root.classify(alpha[:, 1:].flatten()))
    # print(root.classify(new_alpha[0, :, 1:].flatten()))
