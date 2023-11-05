import math
import numpy as np
import itertools
import timeit


def get_uniform_alphas_jaime(n, r, n_alphas):
    # Create a linspace for one dimension
    single_dim_points = np.linspace(0, 1, n_alphas + 2)[1:-1]

    # Create a list of this linspace repeated n*r times
    points_list = [single_dim_points] * (n * r)

    # Use meshgrid to generate the grid of points in n*r-dimensional space
    multi_dim_grid = np.meshgrid(*points_list, indexing="ij")

    # Convert this to a list of coordinates if needed
    coordinates = np.vstack([grid.ravel() for grid in multi_dim_grid]).T

    # Reshape to get the desired shape
    coordinates = coordinates.reshape((n_alphas ** (n * r), n, r))

    # Remove coordinates that do not meet the constraint
    # coord_ij <= coord_i(j+1) for all i,j
    print(coordinates.shape)
    coordinates = coordinates[
        np.all(coordinates[:, :, :-1] < coordinates[:, :, 1:], axis=(1, 2))
    ]
    print(
        coordinates.shape,
        math.comb(n_alphas, r) ** n,
        sum(math.comb(n_alphas - i, r) for i in range(0, n_alphas - 1)),
    )

    return coordinates


def get_uniform_alphas_mine(n, r, n_alphas):
    n_intervals = n_alphas + 2  # Equivalent

    # Variations with repetition
    alpha_indexes = list(itertools.product(range(1, (n_intervals - 1)), repeat=n * r))

    alphas = np.array(alpha_indexes) / (n_intervals - 1)
    alphas = alphas.reshape((n_alphas ** (n * r), n, r))

    # Remove coordinates that do not meet the constraint
    # coord_ij <= coord_i(j+1) for all i,j

    alphas = alphas[np.all(alphas[:, :, :-1] < alphas[:, :, 1:], axis=(1, 2))]

    return alphas


def get_uniform_alphas_mine2(n, r, n_points):
    """
    Get all points in the n*r-dimensional space that are uniformly distributed
    and satisfy the constraint that coord_ij <= coord_i(j+1) for all i,j.

    Parameters
    ----------
    n : int
    r : int
    n_points : int
        Number of interior points in each dimension

    Returns
    -------
    alphas : np.ndarray
        Array of shape ((n_points choose r-1)**n, n, r) containing the coordinates
        of the points in the n*r-dimensional space.
    """

    # Ordered lists of size r-1 choosing from [1, npoints]
    combinations = itertools.combinations(range(1, n_points + 1), r - 1)

    # Variations with repetition
    alpha_indexes = list(itertools.product(combinations, repeat=n))

    # Convert to numpy array and normalize
    alphas = np.array(alpha_indexes) / (n_points + 1)

    print(alphas.shape)

    # Add column of zeros to the left of the second dimension
    alphas = np.insert(alphas, 0, 0, axis=2)

    return alphas


def compare():
    n = 5
    r = 3

    n_alphas = 2

    iterations = 10

    start = timeit.default_timer()
    for _ in range(iterations):
        alphas_jaime = get_uniform_alphas_jaime(n, r, n_alphas)

    stop = timeit.default_timer()
    print("Jaime's method took: ", stop - start)

    start = timeit.default_timer()
    for _ in range(iterations):
        alphas_mine = get_uniform_alphas_mine(n, r, n_alphas)

    stop = timeit.default_timer()

    print("My method took: ", stop - start)

    assert np.allclose(alphas_jaime, alphas_mine)


if __name__ == "__main__":
    # compare()
    n, r = 2, 2
    n_alphas = math.factorial(r)
    print(f"n: {n}, r: {r}, n_alphas: {n_alphas}")
    alphas = get_uniform_alphas_mine2(n, r, n_alphas)
    print(alphas.shape)
    print(alphas)
    # n_points = 3

    # line = np.linspace(0, 1, n_points)

    # X, Y, Z = np.meshgrid(line, line, line)
