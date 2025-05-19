try:
    from src.tree import (
        Polytope,
        hyperplane_intersects_polytope,
        get_simplex_inequalities,
    )
    from utils import get_planes
except ImportError:
    from tree import Polytope, hyperplane_intersects_polytope, get_simplex_inequalities
    from utils import get_planes
    from prueba_tree import Polytope as PolytopeTree

import numpy as np


def split_polytope(
    polytope: Polytope, hyperplane: tuple[np.array, int]
) -> tuple[Polytope, Polytope]:
    """
    Divide the region by the hyperplane. Return the two child polygons and whether the intersection is empty.
    """
    intersection = polytope.add_halfspace(hyperplane)
    intersection.extreme()

    c_hyperplane = (-hyperplane[0], -hyperplane[1])
    complement = polytope.add_halfspace(c_hyperplane)
    complement.extreme()

    return intersection, complement


n, r = 3, 2
simplex_inequalities = get_simplex_inequalities(n, r - 1)
simplex = Polytope(*simplex_inequalities)
simplex.extreme()

simplex_tree = PolytopeTree(*simplex_inequalities)
simplex_tree.extreme()

planes = get_planes(n, r, 0, use_epsilons=True)
candidate_hyperplanes = [(p[0], b) for p in planes for b in p[1]]

for hyperplane in candidate_hyperplanes:
    if hyperplane_intersects_polytope(simplex, hyperplane):
        intersection, complement = split_polytope(simplex, hyperplane)
        print("Intersection:", intersection.vertices)
        print("Complement:", complement.vertices)
        print("Hyperplane:", hyperplane)
        print()

        intersection_tree, complement_tree = simplex_tree.split(hyperplane)
        print("Intersection tree:", intersection_tree.vertices)
        print("Complement tree:", complement_tree.vertices)
        print("Hyperplane tree:", hyperplane)
        print()
    else:
        print("Hyperplane does not intersect simplex.")
