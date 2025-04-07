import numpy as np

def get_simplex_inequalities(n: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Get the inequalities (A, b) for the corner simplex in n dimensions.
    
    Returns:
        tuple: (A, b) where A is a matrix and b is a vector.
    """

    A = np.zeros((n * (r + 1), n * r), dtype=int)
    b = np.zeros(n * (r + 1), dtype=int)

    for i in range(n):
        for j in range(r):
            A[i * (r + 1) + j, i * r + j] = -1
            A[i * (r + 1) + j + 1, i * r + j] = 1

    for i in range(n):
        b[i * (r + 1) : (i + 1) * (r + 1)] = 0
        b[i * (r + 1) + r] = 1
        
    return A, b


