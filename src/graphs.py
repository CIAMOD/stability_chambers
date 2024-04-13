import cProfile
import time
import networkx as nx
from matplotlib import pyplot as plt
import numpy as np
import tqdm
import json

from chambers import (
    get_chamber_dicts_montecarlo,
    get_efficient_N_chunk_size,
    calculate_M_vector,
    unhash_alpha_matrix,
    unhash_M_vector,
)
from transformations import basic_transformation, generate_all_transformations


def create_isomorphism_graph(n: int, r: int, n_alphas: int):
    """
    Create the isomorphism graph for the given parameters.
    """

    print("Creating isomorphism graph for n =", n, "r =", r, "n_alphas =", n_alphas)

    start_time = time.time()
    alpha_to_M, M_to_alpha = get_chamber_dicts_montecarlo(n, r, n_alphas)

    print(
        f"Found {len(alpha_to_M)} unique chambers across all d in {time.time() - start_time:.2f} s",
    )

    start_time = time.time()
    G = nx.MultiDiGraph()

    alphas: np.ndarray = np.array(
        list(
            unhash_alpha_matrix(alpha_hash, n, r) for alpha_hash, _ in alpha_to_M.keys()
        )
    )
    ds = np.array(list(d for _, d in alpha_to_M.keys()))

    # Do all transformations
    for d in np.unique(ds):
        mask = ds == d
        alphas_d = alphas[mask]
        d = int(d)  # JSON does not support numpy integers

        max_N_chunk_size = get_efficient_N_chunk_size(n, r, alphas_d.shape[0])

        tqdm_iterator = tqdm.tqdm(
            generate_all_transformations(n, r),
            total=2 * np.prod(np.arange(1, n + 1)) * (r**n),
            desc="d = " + str(d),
        )

        for bt in tqdm_iterator:
            new_alphas_d, new_d = basic_transformation(alphas_d, d, *bt)
            new_d = int(new_d)  # JSON does not support numpy integers
            new_Ms = calculate_M_vector(new_alphas_d, new_d, max_N_chunk_size)

            for i, new_M in enumerate(new_Ms):
                alpha_hash = alphas_d[i].tobytes()
                new_alpha_hash, new_M_hash = new_alphas_d[i].tobytes(), new_M.tobytes()

                # Get representative
                if (new_M_hash, new_d) not in M_to_alpha:
                    print("WARNING: Found new M vector")
                    print(new_M)
                    print(new_d)
                    print(alphas_d[i])
                    M_to_alpha[(new_M_hash, new_d)] = new_alpha_hash

                rep_alpha_hash = M_to_alpha[(new_M_hash, new_d)]

                # Add edge
                G.add_edge((alpha_hash, d), (rep_alpha_hash, new_d), transformation=bt)

    print(f"Created graph in {time.time() - start_time:.2f} s")

    return G, alpha_to_M


def get_graph_info(graph: nx.Graph, n: int, r: int, n_alphas: int) -> dict:
    """
    1. Number of connected components
    2. List of automorphisms of one member of each connected component

    Returns a dictionary with the information.
    """

    info = {
        "n": n,
        "r": r,
        "n_alphas": n_alphas,
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
    }

    print(
        "Number of connected components:", nx.number_weakly_connected_components(graph)
    )

    info["n_connected_components"] = nx.number_weakly_connected_components(graph)

    connected_components = {}
    for i, component in enumerate(nx.weakly_connected_components(graph)):
        representative = [cand for cand in component if cand[1] == 0][0]

        connected_components[i] = {}

        connected_components[i]["alpha"] = [
            str(row) for row in unhash_alpha_matrix(representative[0], n, r).round(4)
        ]
        connected_components[i]["d"] = representative[1]
        connected_components[i]["n_neighbors"] = len(graph[representative])

        automorphisms = connected_components[i]["automorphisms"] = []
        if representative in graph[representative]:
            for edge in graph[representative][representative].values():
                automorphisms.append(str(edge["transformation"]))

    info["connected_components"] = connected_components

    return info


def main():
    # Stats of the graph (number of nodes, edges, connected components, etc.)
    n, r = 6, 2
    n_alphas = 5000000

    G, _ = create_isomorphism_graph(n, r, n_alphas)

    print(G)

    info = get_graph_info(G, n, r, n_alphas)

    filename = f"graph_info_n{n}_r{r}_n_alphas{n_alphas}.json"

    with open("data/" + filename, "w") as f:
        json.dump(info, f, indent=4)


main()
# from transformations import basic_transformation

# alpha = np.array([[0, 0.1, 0.8, 0.91]])
# d = 2

# dual = ((0,), 1, (0,))
# print("Original alpha", alpha[0])
# print("Original d", d)
# print("M", calculate_M_vector(alpha[np.newaxis, :], d)[0])
# new_alphas, new_d = basic_transformation(alpha[np.newaxis, :], d, *dual)
# print("Dual alpha", new_alphas[0] - new_alphas[0][0][0])
# print("Dual d", new_d)
# print("Dual M", calculate_M_vector(new_alphas, new_d)[0])

# n, r = 1, 4
# n_alphas = 10000
# alpha_to_M, M_to_alpha = get_chamber_dicts_montecarlo(n, r, n_alphas)

# for m_hash, d in M_to_alpha:
#     if d != 0:
#         continue
#     alpha_hash = M_to_alpha[(m_hash, d)]
#     alpha = unhash_alpha_matrix(alpha_hash, n, r)
#     M = unhash_M_vector(m_hash)
#     print(alpha, d, M)

#     bt = ((0,), 1, (0,))  # Dualization
#     new_alphas, new_d = basic_transformation(alpha[np.newaxis, :, :], d, *bt)
#     new_M = calculate_M_vector(new_alphas, new_d)[0]

#     print("After dualization")
#     print(new_alphas[0] - new_alphas[0][0][0], new_d, new_M)

#     print("-" * 10)
