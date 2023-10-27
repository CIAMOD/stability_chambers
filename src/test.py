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

    print(multi_dim_grid[1])

    # Convert this to a list of coordinates if needed
    coordinates = np.vstack([grid.ravel() for grid in multi_dim_grid]).T

    # Reshape to get the desired shape
    coordinates = coordinates.reshape((n_alphas ** (n * r), n, r))

    return coordinates


def get_uniform_alphas_mine(n, r, n_alphas):
    n_intervals = n_alphas + 2  # Equivalent

    # Variations with repetition
    alpha_indexes = list(itertools.product(range(1, (n_intervals - 1)), repeat=n * r))

    alphas = np.array(alpha_indexes) / (n_intervals - 1)
    alphas = alphas.reshape((n_alphas ** (n * r), n, r))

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

    # get_uniform_alphas_jaime(2, 1, 3)

    n_points = 3

    line = np.linspace(0, 1, n_points)

    print(line)

    X, Y = np.meshgrid(line, line)
    print(X)
    print(Y)
