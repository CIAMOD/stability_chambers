"""
Module: morphs.py

This module defines the MorphAnalyzer class which is responsible for:
    - Loading or computing the chamber tree.
    - Traversing the tree to collect all chamber (leaf) nodes.
    - Analyzing the chambers to compute connected components, automorphisms,
      and other morphism-related statistics using invariant transformations.

Usage example:
    from alpha_chamber.core.morphs import MorphAnalyzer

    analyzer = MorphAnalyzer(n=6, r=2, use_mp=False, num_workers=1)
    morph_info = analyzer.analyze()
    analyzer.save_info("data/morph_info_n6_r2.json")
    print(morph_info)
"""

import os
import json
from time import perf_counter
import tqdm

from alpha_chamber.core.tree import TreeNode, compute_tree, load_tree
from alpha_chamber.core.transformations import Transformation 


class MorphAnalyzer:
    """
    A class to analyze morphisms on the chamber tree.

    Attributes:
        n (int): Number of points.
        r (int): Rank.
        use_mp (bool): Whether to use multiprocessing to compute the tree.
        num_workers (int): Number of workers for multiprocessing.
        tree (TreeNode): The root node of the computed (or loaded) tree.
    """

    def __init__(self, n: int, r: int, use_mp: bool = False, num_workers: int = 1, tree_file: str = None):
        """
        Initialize the MorphAnalyzer.

        Args:
            n (int): Number of points.
            r (int): Rank.
            use_mp (bool, optional): Use multiprocessing. Defaults to False.
            num_workers (int, optional): Number of workers if using multiprocessing. Defaults to 1.
            tree_file (str, optional): Path to a precomputed tree file. If provided, the tree is loaded.
        """
        self.n = n
        self.r = r
        self.use_mp = use_mp
        self.num_workers = num_workers
        self.tree = None
        self.transformator = Transformation()

        if tree_file and os.path.exists(tree_file):
            print("Using precomputed tree from:", tree_file)
            self.tree = load_tree(tree_file)
        else:
            print(f"Computing tree for n={n}, r={r} (use_mp={use_mp}, num_workers={num_workers})")
            self.tree = compute_tree(n, r, use_mp, num_workers)

    def get_chamber_nodes(self) -> list:
        """
        Traverse the tree to extract all leaf nodes (chambers).

        Returns:
            list: A list of TreeNode objects representing the chambers.
        """
        chamber_nodes = []
        queue = [self.tree]
        while queue:
            node = queue.pop(0)
            if len(node.children) == 0:
                chamber_nodes.append(node)
            queue.extend(node.children)
        return chamber_nodes

    def analyze(self) -> dict:
        """
        Analyze the tree to compute connected components and automorphisms.

        Returns:
            dict: A dictionary containing the following keys:
                - 'n': number of points,
                - 'r': rank,
                - 'n_connected_components': total connected components,
                - 'connected_components': a list of dictionaries for each component.
        """
        chamber_nodes = self.get_chamber_nodes()
        graph_info = {
            "n": self.n,
            "r": self.r,
            "n_connected_components": 0,
            "connected_components": []
        }
        visited = set()

        for node in tqdm.tqdm(chamber_nodes, desc="Analyzing chambers"):
            if node in visited:
                continue

            comp_info = {
                "alpha_representative": [str(row) for row in node.alpha_representative(self.n, self.r).round(4)],
                "n_neighbors": 0,
                "n_automorphisms": 0,
                "automorphisms": []
            }
            # Get a 3D array version of the representative for transformations.
            alpha_rep = node.alpha_representative(self.n, self.r)[None, :, :]
            neighbors = set()

            for bt in self.transformator.generate_d0_invariant_transformations(self.n, self.r):
                new_alpha, new_d = self.transformator.basic_transformation(alpha_rep, 0, *bt)
                # Adjust new_alpha by subtracting the first column from others.
                new_alpha[0] -= new_alpha[0, :, 0][:, None]
                assert new_d == 0, "Degree should remain 0 after d0-invariant transformation."
                new_centroid = new_alpha[0, :, 1:].flatten()
                new_node = self.tree.classify(new_centroid)

                if new_node != node and new_node not in neighbors:
                    comp_info["n_neighbors"] += 1
                    visited.add(new_node)
                    neighbors.add(new_node)
                elif new_node == node:
                    comp_info["n_automorphisms"] += 1
                    comp_info["automorphisms"].append(str(bt))

            visited.add(node)
            graph_info["connected_components"].append(comp_info)
            graph_info["n_connected_components"] += 1

        return graph_info

    def save_info(self, filename: str):
        """
        Save the computed morph information to a JSON file.

        Args:
            filename (str): Output filename (e.g., "data/morph_info_n6_r2.json").
        """
        info = self.analyze()
        start_save = perf_counter()
        with open(filename, "w") as f:
            json.dump(info, f, indent=4)
        print(f"Saved morph info to {filename} in {perf_counter() - start_save:.2f} s")
        return info


def main():
    start = perf_counter()
    n, r = 6, 2
    print("Calculating connected components for n =", n, "and r =", r)
    analyzer = MorphAnalyzer(n=n, r=r, use_mp=False, num_workers=1)
    chamber_nodes = analyzer.get_chamber_nodes()
    print(f"Got {len(chamber_nodes)} chamber nodes in {perf_counter() - start:.2f} s")
    start_analysis = perf_counter()
    morph_info = analyzer.analyze()
    print(f"Analyzed morphs in {perf_counter() - start_analysis:.2f} s")
    filename = f"data/morph_info_n{n}_r{r}.json"
    with open(filename, "w") as f:
        json.dump(morph_info, f, indent=4)
    print(f"Found {morph_info['n_connected_components']} connected components in {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
    # Alternatively, for profiling:
    # import cProfile
    # cProfile.run("main()", sort='cumtime')
