import json
import numpy as np

try:
    from src.transformations import (
        generate_all_d0_transformations,
        basic_transformation,
        get_transformation_type_id,
    )
    from src.tree import load_tree
    from src.utils import get_random_alpha_matrices, get_planes
    from morphs import TreeNode, get_chamber_nodes
except ImportError:
    from transformations import (
        generate_all_d0_transformations,
        basic_transformation,
        get_transformation_type_id,
    )
    from tree import load_tree, compute_tree
    from utils import get_random_alpha_matrices, get_planes
    from morphs import TreeNode, get_chamber_nodes


def check_point_inside_hypercube(point: np.ndarray, n: int) -> bool:
    """
    1. Reshape point to a matrix of size n x r-1
    2. Check if all coordinates in r direction are sorted and between 0 and 1
    """
    point = point.reshape(n, -1)
    return np.all(np.diff(point, axis=1) > 0) and np.all((point > 0) & (point < 1))


def get_alphas_around_planes(n: int, r: int, n_alphas_per_plane: int) -> np.ndarray:
    """
    Pick randomly n_alphas_per_plane points around all planes.
    Note that n_planes must be less than n_alphas.
    """

    planes = get_planes(n, r, 0, True)

    alphas = []
    for plane in planes:
        v, b = np.array(plane[0]), plane[-1]
        plane_points = []
        while len(plane_points) < n_alphas_per_plane:
            alpha = get_random_alpha_matrices(1, n, r, True)[0]
            lb, ub = alpha[-1, -2], 1
            point = alpha[:, 1:].flatten()
            # Choose last coordinate to fulfill the plane equation
            z = (b - np.dot(v[:-1], point[:-1])) / v[-1]
            if z < lb or z > ub:
                continue
            point[-1] = z
            plane_points.append(point)

        # Generate alphas in both directions perpendicular to the plane
        for point in plane_points:
            normal = v / np.linalg.norm(v)

            gamma = np.random.uniform(-0.01, 0.01)
            alpha1 = point + gamma * normal
            while not check_point_inside_hypercube(alpha1, n):
                alpha1 = point + gamma * normal
                gamma /= 3

            alphas.append(alpha1.reshape(n, r - 1))

    # Add column of zeros
    alphas = np.array(alphas)
    zeros = np.zeros((n_alphas_per_plane, n, 1))

    return np.concatenate([zeros, alphas], axis=-1)


def get_alphas_per_chamber(tree: TreeNode, n: int, r: int, n_alphas_per_chamber: int):
    """
    Get n_alphas_per_chamber points per chamber, randomly perturbing the centroid, always checking that the point is the hypercube and the same chamber.
    """

    def same_chamber(centroid, perturbed_centroid):
        node = tree.classify(centroid)
        new_node = tree.classify(perturbed_centroid)
        return node == new_node

    alphas = []
    for chamber in get_chamber_nodes(tree):
        centroid = chamber.centroid
        new_alphas = []
        base_noise = 0.01
        while len(new_alphas) < n_alphas_per_chamber:
            perturbed_centroid = centroid + np.random.uniform(
                -base_noise, base_noise, (n, r - 1)
            )
            if check_point_inside_hypercube(perturbed_centroid, n) and same_chamber(
                centroid, perturbed_centroid
            ):
                new_alphas.append(perturbed_centroid)
            else:
                base_noise /= 3

        alphas.extend(new_alphas)

    return np.array(alphas)


def generate_dataset(
    n: int,
    r: int,
    alphas: np.ndarray | list[np.array],
    tree_path: str,
    output_path: str = None,
):
    """
    Generate a dataset of points and its automorphisms.

    Parameters
    ----------
    n : int
        Dimension of the hypercube.
    r : int
        Number of rotations.
    alphas : np.ndarray
        List of points to classify.
    alpha_type : list[int]
        Type of points to classify. 0-> montecarlo, 1-> around planes, 2-> centroids.
    tree_path : str
        Path to the tree file.
    output_path : str
        Path to save the dataset.
    """
    try:
        root = load_tree(tree_path)
        print("Tree loaded")
    except FileNotFoundError:
        root = compute_tree(n, r)
        root.save(tree_path)

    if output_path is None:
        output_path = f"data/dataset_n{n}_r{r}_a{n_alphas}.json"

    # Generate points
    visited = {}
    data = []
    for alpha in alphas:
        # Classify point
        centroid = alpha[:, 1:].flatten()
        node = root.classify(centroid)

        # Check if chamber was already visited
        if node in visited:
            automorphisms = visited[node]
            data.append(
                {
                    "alpha": alpha.tolist(),
                    "automorphisms": automorphisms,
                }
            )
            continue

        # Get automorphisms for the chamber
        automorphisms = [0] * 8
        for bt in generate_all_d0_transformations(n, r):
            new_alpha, _ = basic_transformation(alpha[None, :, :], 0, *bt)
            new_alpha[0] -= new_alpha[0, :, 0][:, None]
            new_centroid = new_alpha[0, :, 1:].flatten()
            new_node = root.classify(new_centroid)
            if new_node == node:
                automorphisms[get_transformation_type_id(bt)] += 1
        visited[node] = automorphisms

        data.append(
            {
                "alpha": alpha.tolist(),
                "automorphisms": automorphisms,
            }
        )

    with open(output_path, "w") as f:
        json.dump(data, f)

    print("Dataset saved")


def get_dataset_distribution():
    """
    Get datasets stats to evenly distribute the points in the dataset.
    """
    n_chambers_dict = {
        1: {2: 1, 3: 2, 4: 4, 5: 14, 6: 80, 7: 1296, 8: 76724, 9: 5315121},
        2: {2: 2, 3: 12, 4: 640, 5: 4748330},
        3: {2: 5, 3: 720, 4: 1984886},
        4: {2: 24, 3: 4868610},
        5: {2: 409},
        6: {2: 31916},
        7: {2: 10834621},
    }

    n_planes_dict = {
        1: {2: 0, 3: 1, 4: 3, 5: 11, 6: 21, 7: 65, 8: 129},
        2: {2: 1, 3: 9, 4: 41, 5: 215, 6: 799, 7: 3927, 8: 15049},
        3: {2: 4, 3: 45, 4: 344, 5: 3075, 6: 21379, 7: 186837, 8: 1354856},
        4: {2: 12, 3: 189, 4: 2540, 5: 39875, 6: 515229, 7: 8200787, 8: 112008812},
        5: {2: 32, 3: 729, 4: 17840, 5: 491875, 6: 11827979, 7: 345458281},
        6: {2: 80, 3: 2673, 4: 122384, 5: 5871875, 6: 264528629},
        7: {2: 192, 3: 9477, 4: 828416, 5: 68421875},
        8: {2: 448, 3: 32805},
    }

    nrs = {
        1: [3, 4, 5, 6, 7],
        2: [2, 3, 4],
        3: [2, 3],
        4: [2],
        5: [2],
        # 6: [2],
    }

    # Print average number of chamers
    avg_chambers = 0
    for n, rs in nrs.items():
        for r in rs:
            avg_chambers += n_chambers_dict[n][r]
    avg_chambers //= sum(len(rs) for rs in nrs.values())
    print("Average number of chambers:", avg_chambers)

    stats = {}

    total_size = 0
    for n, rs in nrs.items():
        for r in rs:
            if max(n_chambers_dict[n][r], n_planes_dict[n][r]) < avg_chambers:
                n_alphas_per_chamber = avg_chambers // n_chambers_dict[n][r]
                n_alphas_per_plane = avg_chambers // n_planes_dict[n][r]
                n_alphas_montecarlo = max(
                    n_alphas_per_chamber * n_chambers_dict[n][r],
                    n_alphas_per_plane * n_planes_dict[n][r],
                )
            elif n_planes_dict[n][r] > n_chambers_dict[n][r]:
                n_alphas_per_chamber = n_chambers_dict[n][r] // n_planes_dict[n][r]
                n_alphas_per_plane = 1
                n_alphas_montecarlo = n_planes_dict[n][r]
            else:
                n_alphas_per_chamber = 1
                n_alphas_per_plane = n_chambers_dict[n][r] // n_planes_dict[n][r]
                n_alphas_montecarlo = n_chambers_dict[n][r]

            print("n:", n, "r:", r)
            print("Montercarlo:\t", n_alphas_montecarlo)
            print("Planes:\t\t", n_alphas_per_plane * n_planes_dict[n][r])
            print("Centroids:\t", n_alphas_per_chamber * n_chambers_dict[n][r])
            print()

            total_size += (
                n_alphas_montecarlo
                + n_alphas_per_plane * n_planes_dict[n][r]
                + n_alphas_per_chamber * n_chambers_dict[n][r]
            )

            stats[(n, r)] = {
                "n_alphas_montecarlo": n_alphas_montecarlo,
                "n_alphas_per_plane": n_alphas_per_plane,
                "n_alphas_per_chamber": n_alphas_per_chamber,
            }

    print("Total size:", total_size)

    return stats


def main():
    n, r = 3, 3
    n_alphas_montecarlo = 20
    n_alphas_per_plane = 20
    n_alphas_per_chamber = 1
    tree_path = f"data/tree_n{n}_r{r}.json"
    output_folder = "data/dataset"
    output_path = (
        f"data/dataset_n{n}_r{r}_{n_alphas_montecarlo}_{n_alphas_per_plane}.json"
    )
    alphas_montecarlo = get_random_alpha_matrices(n_alphas_montecarlo, n, r, True)
    alphas_around_planes = get_alphas_around_planes(n, r, n_alphas_per_plane)
    alphas = np.concatenate([alphas_montecarlo, alphas_around_planes])
    alphas_type = [1] * n_alphas_per_plane + [0] * n_alphas_montecarlo
    generate_dataset(n, r, alphas, alphas_type, tree_path, output_path)


if __name__ == "__main__":
    # main()
    get_dataset_distribution()
