import numpy as np
import polytope as pc


def get_simplex_vertices(n: int, r: int):
    """
    Get the vertices of the corner simplex in n dimensions.
    """

    cube = pc.box2poly([[0, 1]] * n * (r - 1))

    print("CUBE")
    print(pc.extreme(cube))

    A = np.array([[1, 0, 0]])
    b = np.array([0.5])

    unbounded = pc.Polytope(A, b)

    print(cube.intersect(unbounded))

    # A = np.array(
    #     [
    #         [-1, 0, 0, 0, 0, 0],  # x1 >= 0
    #         [1, -1, 0, 0, 0, 0],  # x2 >= x1
    #         [0, 1, -1, 0, 0, 0],  # x3 >= x2
    #         [0, 0, 1, 0, 0, 0],  # 1 >= x3
    #         [0, 0, 0, -1, 0, 0],  # x4 >= 0
    #         [0, 0, 0, 1, -1, 0],  # x5 >= x4
    #         [0, 0, 0, 0, 1, -1],  # x6 >= x5
    #         [0, 0, 0, 0, 0, 1],  # 1 >= x6
    #     ]
    # )
    # b = np.array([0, 0, 0, 1, 0, 0, 0, 1])

    # simplex = pc.Polytope(A, b)
    # print("SIMPLEX")
    # vertices = pc.extreme(simplex)
    # print(vertices)
    # print(len(vertices))


get_simplex_vertices(1, 4)
