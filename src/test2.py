import numpy as np

# Define dimensions and number of points in each dimension
N = 3  # Number of points in each dimension
n = 3  # Example value
r = 1  # Example value


# Create a linspace for one dimension
single_dim_points = np.linspace(0, 1, N + 2)[1:-1]


# Create a list of this linspace repeated n*r times
points_list = [single_dim_points] * (n * r)


# Use meshgrid to generate the grid of points in n*r-dimensional space
multi_dim_grid = np.meshgrid(*points_list, indexing="ij")


# Convert this to a list of coordinates if needed
coordinates = np.vstack([grid.ravel() for grid in multi_dim_grid]).T
coordinates = coordinates.reshape((N ** (n * r), n, r))

print(coordinates)
