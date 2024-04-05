import networkx as nx
from matplotlib import pyplot as plt
import numpy as np
import tqdm

try:
    from src.chambers import (
        get_chamber_dicts_montecarlo,
        calculate_M_vector,
        unhash_alpha_matrix,
        unhash_M_vector,
    )
    from src.transformations import basic_transformation, generate_all_transformations
except ImportError:
    from chambers import (
        get_chamber_dicts_montecarlo,
        calculate_M_vector,
        unhash_alpha_matrix,
        unhash_M_vector,
    )
    from transformations import basic_transformation, generate_all_transformations


def pretty_node(node):
    return (unhash_M_vector(alpha_to_M[node][0]).tolist(), node[1])


def create_isomorphism_graph(n: int, r: int, n_alphas: int):
    """
    Create the isomorphism graph for the given parameters.
    """

    alpha_to_M, M_to_alpha = get_chamber_dicts_montecarlo(n, r, n_alphas)

    print("Found", len(alpha_to_M), "unique chambers across all d.")

    G = nx.MultiDiGraph()

    for alpha_hash, d in tqdm.tqdm(alpha_to_M.keys()):
        alpha = unhash_alpha_matrix(alpha_hash, n, r)

        # Do all transformations
        for bt in generate_all_transformations(n, r):
            new_alpha, new_d = basic_transformation(alpha, d, *bt)
            new_M = calculate_M_vector(new_alpha, new_d)
            new_alpha_hash, new_M_hash = alpha.tobytes(), new_M.tobytes()

            # Get representative
            if (new_M_hash, new_d) not in M_to_alpha:
                print("WARNING: Found new M vector")
                M_to_alpha[(new_M_hash, new_d)] = new_alpha_hash

            rep_alpha_hash = M_to_alpha[(new_M_hash, new_d)]

            # Add edge
            G.add_edge((alpha_hash, d), (rep_alpha_hash, new_d), transformation=bt)

    return G, alpha_to_M


# Stats of the graph (number of nodes, edges, connected components, etc.)
n, r = 5, 2
n_alphas = 100000

G, alpha_to_M = create_isomorphism_graph(n, r, n_alphas)

print(G)
print("Connected components:", nx.number_weakly_connected_components(G))



# print("Automorphisms of each node:")
# for node in G.nodes:
#     # number of edges to itself
#     print(pretty_node(node), G.number_of_edges(node, node))

# For each node print the edges
# for node in G.nodes:
#     print("VERTEX:", pretty_node(node))
#     for edge in set(G.edges(node)):
#         print("  NEIGHBOR:", pretty_node(edge[1]))
#         for transformation in G.get_edge_data(*edge).values():
#             print("    TRANSFORMATION:", transformation["transformation"])

# Postition of each node in the graph is (alpha_unhashed[:,1] + [d+0.5;0])
# pos = {k: (alpha_to_M[(k, d)][1] + np.array([d + 0.5, 0])) for k, d in G.nodes}
# pos = nx.spring_layout(G)
# # Draw the graph

# # Labels are unhashed_M_vectors, d
# labels = {k: pretty_node(k) for k in G.nodes}

# plt.figure(figsize=(10, 5))
# plt.title(f"Isomorphism graph for n={n}, r={r}")
# nx.draw(G, pos, with_labels=True, labels=labels, node_size=10, node_color="lightblue")
# axis = plt.gca()
# axis.set_xlim([1.2 * x for x in axis.get_xlim()])
# axis.set_ylim([1.2 * y for y in axis.get_ylim()])
# plt.show()
