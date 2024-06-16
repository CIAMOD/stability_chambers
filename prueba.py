import matplotlib.pyplot as plt

# Provided map data
map_data = {
    "metric": {
        "boundary": [
            [-1.4, -1.4],
            [0.6, -1.4],
            [0.6, -1.0],
            [0.2, -1.0],
            [0.6, -1.0],
            [0.6, -1.4],
            [1.0, -1.4],
            [1.0, -1.0],
            [1.0, -1.4],
            [1.4, -1.4],
            [1.4, -0.6],
            [0.6, -0.6],
            [1.4, -0.6],
            [1.4, 1.0],
            [1.0, 1.0],
            [1.4, 1.0],
            [1.4, 1.4],
            [-0.6, 1.4],
            [-0.6, 1.0],
            [-0.2, 1.0],
            [-0.6, 1.0],
            [-0.6, 1.4],
            [-1.0, 1.4],
            [-1.0, 1.0],
            [-1.0, 1.4],
            [-1.4, 1.4],
            [-1.4, 0.6],
            [-0.6, 0.6],
            [-0.6, 0.2],
            [-1.0, 0.2],
            [-0.6, 0.2],
            [-0.6, 0.6],
            [-1.4, 0.6],
            [-1.4, -0.2],
            [-0.6, -0.2],
            [-1.4, -0.2],
            [-1.4, -1.0],
            [-1.0, -1.0],
            [-1.4, -1.0],
            [-1.4, -1.4],
        ],
        "holes": [
            [[0.2, -0.2], [0.2, 0.2], [-0.2, 0.2], [-0.2, -0.2]],
            [[1.0, -0.2], [1.0, 0.2], [0.6, 0.2], [0.6, -0.2]],
            [[-0.6, -1.0], [-0.2, -1.0], [-0.6, -1.0]],
            [[-1.0, -0.6], [0.2, -0.6], [-1.0, -0.6]],
            [[-0.2, 0.6], [1.0, 0.6], [-0.2, 0.6]],
            [[0.2, 1.0], [0.6, 1.0], [0.2, 1.0]],
        ],
    }
}

# Extract boundary and holes
boundary = map_data["metric"]["boundary"]
holes = map_data["metric"]["holes"]

# Create figure and axis
fig, ax = plt.subplots()

# Plot the boundary
boundary_x, boundary_y = zip(*boundary)
ax.plot(boundary_x, boundary_y, label="Boundary", color="black")

# Plot the holes
for hole in holes:
    hole_x, hole_y = zip(*hole)
    # To close the hole polygons, we add the first point again at the end
    hole_x += (hole_x[0],)
    hole_y += (hole_y[0],)
    ax.plot(hole_x, hole_y, label="Hole", linestyle="--", color="red")

# Set aspect of the plot to be equal
ax.set_aspect("equal")

# Add labels and legend
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.title("Map with Boundary and Holes")
# plt.legend()

# Show plot
plt.show()
