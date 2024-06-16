from pypoman import compute_polytope_vertices
import numpy as np
import polytope as pc

A = np.array([[-1, 0, 0], [1, -1, 0], [0, 1, -1], [0, 0, 1], [-3, 1, 1]])
b = np.array([0, 0, 0, 1, 0])
print(A.shape, b.shape)

vertices = compute_polytope_vertices(A, b)

print(len(vertices))
print(vertices)

p = pc.Polytope(A, b)

print("Vertices:")
print(len(pc.extreme(p)))
print(pc.extreme(p))
