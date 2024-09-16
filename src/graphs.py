import numpy as np
import cProfile
from time import perf_counter
import networkx as nx
from matplotlib import pyplot as plt
import tqdm
import json


try:
    from src.utils import (
        get_efficient_N_chunk_size,
        calculate_M_vector,
        unhash_alpha_matrix,
    )
    from src.montecarlo import get_chamber_dicts_montecarlo
    from src.transformations import basic_transformation, generate_all_transformations
except:
    from utils import (
        get_efficient_N_chunk_size,
        calculate_M_vector,
        unhash_alpha_matrix,
    )
    from montecarlo import get_chamber_dicts_montecarlo
    from transformations import basic_transformation, generate_all_transformations


def create_isomorphism_graph(n: int, r: int, n_alphas: int):
    """
    Create the isomorphism graph for the given parameters.
    """

    start_time = perf_counter()
    alpha_to_M, M_to_alpha = get_chamber_dicts_montecarlo(n, r, n_alphas)

    assert len(alpha_to_M) % r == 0
    print(
        f"Found {len(alpha_to_M)//r} unique chambers on each d in {perf_counter() - start_time:.2f} s",
    )

    start_time = perf_counter()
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

    print(f"Created {G} in {perf_counter() - start_time:.2f} s")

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

        connected_components[i]["n_automorphisms"] = len(automorphisms)

    info["connected_components"] = connected_components

    return info


def montecarlo_graph(n: int, r: int, n_alphas: int):
    print(f"Creating isomorphism graph for n = {n}, r = {r} and n_alphas = {n_alphas}")
    start_time = perf_counter()
    G, _ = create_isomorphism_graph(n, r, n_alphas)

    info = get_graph_info(G, n, r, n_alphas)

    filename = f"graph_info_n{n}_r{r}_n_alphas{n_alphas}.json"

    with open("data/" + filename, "w") as f:
        json.dump(info, f, indent=4)

    print(f"Elapsed time: {perf_counter() - start_time:.2f} s")


def main():
    # Stats of the graph (number of nodes, edges, connected components, etc.)
    n, r = 5, 2
    n_alphas = 100000

    G, _ = create_isomorphism_graph(n, r, n_alphas)
    print(G)

    info = get_graph_info(G, n, r, n_alphas)

    filename = f"graph_info_n{n}_r{r}_n_alphas{n_alphas}.json"

    with open("data/" + filename, "w") as f:
        json.dump(info, f, indent=4)


def count_automorphisms(alpha: np.ndarray, d: int):
    M = calculate_M_vector(alpha[np.newaxis, :], d)[0]

    n_automorphisms = 0
    for bt in generate_all_transformations(alpha.shape[0], alpha.shape[1]):
        new_alphas, new_d = basic_transformation(alpha[np.newaxis, :], d, *bt)
        new_M = calculate_M_vector(new_alphas, new_d)[0]
        if np.allclose(M, new_M) and d == new_d:
            n_automorphisms += 1

    return n_automorphisms


if __name__ == "__main__":
    main()
    # cProfile.run("main()", sort="cumtime")

    # from transformations import basic_transformation

    # alpha = np.array([[0.0, 0.5], [0.0, 0.5], [0.0, 0.5]])
    # alpha = np.array([[0.0, 0.25], [0.0, 0.25], [0.0, 0.75]])
    # d = 0
    # t = ((0, 2, 1), 1, (0, 0, 0))

    # print("Original alpha", alpha)
    # print("Original d", d)
    # print("M", calculate_M_vector(alpha[np.newaxis, :], d)[0])
    # new_alphas, new_d = basic_transformation(alpha[np.newaxis, :], d, *t)
    # print("Dual alpha", new_alphas[0] - new_alphas[0][:, 0].reshape(-1, 1))
    # print("Dual d", new_d)
    # print("Dual M", calculate_M_vector(new_alphas, new_d)[0])

    # print(count_automorphisms(alpha, d))
