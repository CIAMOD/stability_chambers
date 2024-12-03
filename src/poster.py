import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

points = np.array(
    [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ]
)
hull = ConvexHull(points)

# plot each triangle as a separate object
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

# Plot the points
# ax.scatter(points[:, 0], points[:, 1], points[:, 2], color="black", alpha=1)

# Plot each triangle of the convex hull as a 3d polygon
# ax.plot_trisurf(
#     points[:, 0],
#     points[:, 1],
#     points[:, 2],
#     triangles=hull.simplices,
#     alpha=0.7,
#     color="gray",
# )

# Plot 3x-y plane
x = np.linspace(0, 1, 10)
y = np.linspace(0, 1, 10)
X, Y = np.meshgrid(x, y)
ax.plot_surface(X, Y, 3 * X - Y, alpha=0.5, color="gray")
ax.plot_surface(X, Y, X + Y, alpha=0.5, color="gray")
ax.plot_surface(X, Y, -X + 3 * Y, alpha=0.5, color="gray")

# set the limits
ax.set_xlim([0, 1.1])
ax.set_ylim([0, 1.1])
ax.set_zlim([0, 1.1])

# Plot arrows for axes
ax.quiver(0, 0, 0, 1.2, 0, 0, color="gray", arrow_length_ratio=0.05)
ax.quiver(0, 0, 0, 0, 1.2, 0, color="gray", arrow_length_ratio=0.05)
ax.quiver(0, 0, 0, 0, 0, 1.2, color="gray", arrow_length_ratio=0.05)

# No ticks numbers
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.set_zticklabels([])

# Set the view angle
ax.view_init(elev=10, azim=30)

ax.axis("off")

plt.show()
