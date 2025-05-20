try:
    from src.utils import calculate_M_vector
    from src.transformations import (
        generate_d_invariant_transformations,
        basic_transformation,
    )
except ImportError:
    from utils import calculate_M_vector
    from transformations import (
        generate_d_invariant_transformations,
        basic_transformation,
    )
import numpy as np


def count_automorphisms(alpha: np.ndarray, d: int):
    M = calculate_M_vector(alpha[np.newaxis, :], d)[0]

    n_automorphisms = 0
    for bt in generate_d_invariant_transformations(alpha.shape[0], alpha.shape[1], d):
        new_alphas, new_d = basic_transformation(alpha[np.newaxis, :], d, *bt)
        new_M = calculate_M_vector(new_alphas, new_d)[0]
        if np.allclose(M, new_M) and d == new_d:
            n_automorphisms += 1

    return n_automorphisms
