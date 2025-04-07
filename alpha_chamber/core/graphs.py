"""
Module: graphs.py

This module provides a class-based interface for constructing and analyzing
the isomorphism graph associated with the chamber decomposition.
The main class, GraphBuilder, creates a directed multigraph where each node
represents an alpha matrix (or its equivalence class) and edges represent a basic
transformation (pullback, Hecke, and dualization).

Example usage:
    from alpha_chamber.core.graphs import GraphBuilder

    builder = GraphBuilder(n=5, r=2, n_alphas=100000)
    graph, alpha_to_M = builder.build_graph()
    info = GraphBuilder.get_graph_info(graph, n=5, r=2, n_alphas=100000)
    print(info)
"""

import numpy as np
from time import perf_counter
import networkx as nx
import json
import tqdm

from alpha_chamber.utils import get_efficient_N_chunk_size, calculate_M_vector, unhash_alpha_matrix
from alpha_chamber.core.transformations import Transformation 
from alpha_chamber.core.montecarlo import MonteCarloEstimator


class GraphBuilder:
    """
    A class to build and analyze the isomorphism graph associated with the chamber decomposition.

    Attributes:
        n (int): Number of points.
        r (int): Rank.
        n_alphas (int): Number of random alpha matrices to consider.
        graph (nx.MultiDiGraph): The constructed graph.
        alpha_to_M (dict): A dictionary mapping (alpha_hash, d) to M vector hash.
    """

    def __init__(self, n: int, r: int, n_alphas: int):
        self.n = n
        self.r = r
        self.n_alphas = n_alphas
        self.graph = None
        self.alpha_to_M = None
        self.mc_estimator = MonteCarloEstimator(self.n, self.r, n_alphas=self.n_alphas)
        self.transformator = Transformation()

    def build_graph(self) -> tuple[nx.MultiDiGraph, dict]:
        """
        Build the isomorphism graph using a Monte Carlo approach.
        
        Returns:
            tuple: A tuple (graph, alpha_to_M) where 'graph' is a networkx.MultiDiGraph
                   representing the isomorphism graph, and 'alpha_to_M' is the dictionary
                   mapping each (alpha_hash, d) pair to the corresponding M vector hash.
        """
        t0 = perf_counter()
        # Obtain the chamber dictionaries via Monte Carlo sampling.
        # alpha_to_M maps (alpha_hash, d) -> M_hash.
        self.alpha_to_M, M_to_alpha = self.mc_estimator.get_chamber_dicts_montecarlo()
        # Each degree d should have an equal number of chambers; this check ensures consistency.
        assert len(self.alpha_to_M) % self.r == 0
        print(f"Found {len(self.alpha_to_M)//self.r} unique chambers per degree in {perf_counter() - t0:.2f} s")
        
        t1 = perf_counter()
        G = nx.MultiDiGraph()
        
        # Reconstruct the alpha matrices from the dictionary keys.
        alphas = np.array([unhash_alpha_matrix(alpha_hash, self.n, self.r) for (alpha_hash, _ ) in self.alpha_to_M.keys()])
        ds = np.array([d for (_, d) in self.alpha_to_M.keys()])
        
        # Process each unique degree d.
        for d in np.unique(ds):
            mask = ds == d
            alphas_d = alphas[mask]
            d_int = int(d)  # Ensure d is a plain Python int.
            max_N_chunk_size = get_efficient_N_chunk_size(self.n, self.r, alphas_d.shape[0])
            
            # Iterate over all possible basic transformations.
            tqdm_iterator = tqdm.tqdm(
                self.transformator.generate_all_transformations(self.n, self.r),
                total=2 * np.prod(np.arange(1, self.n + 1)) * (self.r ** self.n),
                desc=f"d = {d_int}"
            )
            
            for bt in tqdm_iterator:
                new_alphas_d, new_d = self.transformator.basic_transformation(alphas_d, d_int, *bt)
                new_d_int = int(new_d)
                new_Ms = calculate_M_vector(new_alphas_d, new_d_int, max_N_chunk_size)
                
                for i, new_M in enumerate(new_Ms):
                    alpha_hash = alphas_d[i].tobytes()
                    new_alpha_hash = new_alphas_d[i].tobytes()
                    new_M_hash = new_M.tobytes()
                    
                    # If a representative for the new M vector isn't found, add one.
                    if (new_M_hash, new_d_int) not in M_to_alpha:
                        print("WARNING: Found new M vector")
                        print(new_M)
                        print(new_d_int)
                        print(alphas_d[i])
                        M_to_alpha[(new_M_hash, new_d_int)] = new_alpha_hash
                    
                    rep_alpha_hash = M_to_alpha[(new_M_hash, new_d_int)]
                    # Add a directed edge from the original alpha to the representative.
                    G.add_edge((alpha_hash, d_int), (rep_alpha_hash, new_d_int), transformation=bt)
        
        print(f"Created graph {G} in {perf_counter() - t1:.2f} s")
        self.graph = G
        return self.graph, self.alpha_to_M

    @staticmethod
    def get_graph_info(graph: nx.Graph, n: int, r: int, n_alphas: int) -> dict:
        """
        Analyze the graph to compute key information such as:
            - Number of nodes and edges.
            - Number of connected components.
            - A representative alpha matrix and its neighbors for each connected component.
        
        Parameters:
            graph (nx.Graph): The isomorphism graph.
            n (int): Number of points.
            r (int): Rank.
            n_alphas (int): Number of alpha matrices used.
        
        Returns:
            dict: A dictionary with keys 'n', 'r', 'n_alphas', 'n_nodes', 'n_edges',
                'n_connected_components', and 'connected_components' (with details per component).
        """
        info = {
            "n": n,
            "r": r,
            "n_alphas": n_alphas,
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
        }
        
        connected_components = {}
        num_components = 0
        for i, component in enumerate(nx.weakly_connected_components(graph)):
            # Select a representative node from the component that has degree information.
            representative = [node for node in component if node[1] == 0][0]
            comp_info = {}
            # Unhash the alpha matrix for display.
            comp_info["alpha"] = [str(row) for row in np.around(unhash_alpha_matrix(representative[0], n, r), 4)]
            comp_info["d"] = representative[1]
            comp_info["n_neighbors"] = len(graph[representative])
            automorphisms = []
            # If there are self-edges, extract transformation info.
            if representative in graph[representative]:
                for edge in graph[representative][representative].values():
                    automorphisms.append(str(edge["transformation"]))
            comp_info["automorphisms"] = automorphisms
            comp_info["n_automorphisms"] = len(automorphisms)
            
            connected_components[i] = comp_info
            num_components += 1
        
        info["n_connected_components"] = num_components
        info["connected_components"] = connected_components
        return info

    @staticmethod
    def count_automorphisms(alpha: np.ndarray, d: int) -> int:
        """
        Count the number of automorphisms (self-transformations) for a given alpha matrix.
        
        Parameters:
            alpha (np.ndarray): An alpha matrix of shape (n, r).
            d (int): The degree.
        
        Returns:
            int: Number of automorphisms.
        """
        # Compute the M vector for the given alpha.
        M = calculate_M_vector(alpha[np.newaxis, :], d)[0]
        n_automorphisms = 0
        transformator = Transformation()
        # Iterate over all basic transformations.
        for bt in transformator.generate_all_transformations(alpha.shape[0], alpha.shape[1]):
            # Apply the transformation to the alpha matrix and compute the new M vector.
            new_alphas, new_d = transformator.basic_transformation(alpha[np.newaxis, :], d, *bt)
            new_M = calculate_M_vector(new_alphas, new_d)[0]
            # Check if the new M vector is equal to the original M vector.
            # If the transformation is a self-transformation, increment the count.
            # Note: We use np.allclose to handle numerical precision issues.
            # Also check if the degree remains the same.
            if np.allclose(M, new_M) and d == new_d:
                n_automorphisms += 1
        return n_automorphisms


# For testing purposes, you can include a main block.
if __name__ == "__main__":
    # Example: Build a graph for n=5, r=2 using 100,000 alphas.
    n, r, n_alphas = 5, 2, 100000
    builder = GraphBuilder(n, r, n_alphas)
    graph, _ = builder.build_graph()
    info = GraphBuilder.get_graph_info(graph, n, r, n_alphas)
    print(json.dumps(info, indent=4))
