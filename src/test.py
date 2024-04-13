import timeit
import numpy as np


def indep_roll2(arr, shifts):
    rows, column_indices = np.ogrid[: arr.shape[1], : arr.shape[2]]

    shifts %= arr.shape[2]
    column_indices = column_indices - shifts[:, np.newaxis]

    result = arr[:, rows, column_indices]

    return result


def indep_roll(arr, shifts, axis=1):
    """Apply an independent roll for each dimensions of a single axis.

    Parameters
    ----------
    arr : np.ndarray
        Array of any shape.

    shifts : np.ndarray
        How many shifting to use for each dimension. Shape: `(arr.shape[axis],)`.

    axis : int
        Axis along which elements are shifted.
    """
    arr = np.swapaxes(arr, axis, -1)
    all_idcs = np.ogrid[[slice(0, n) for n in arr.shape]]

    # Convert to a positive shift
    shifts[shifts < 0] += arr.shape[-1]
    all_idcs[-1] = all_idcs[-1] - shifts[:, np.newaxis]

    result = arr[tuple(all_idcs)]
    arr = np.swapaxes(result, -1, axis)
    return arr


def normal_roll(arr, shifts):
    """Apply a roll for all dimensions of a single axis.

    Parameters
    ----------
    arr : np.ndarray
        Array of shape [batch, n, r].

    shifts : np.ndarray
        How many shifting to use for each row. Shape: `(arr.shape[axis],)`.
    """
    for alpha in arr:
        for i in range(arr.shape[-2]):
            alpha[i] = np.roll(alpha[i], shifts[i])
    return arr


# a = np.random.randint(0, 10, (1, 3, 4))
# print(a)

# shifts = np.array([-1, 1, 2])

# print(indep_roll2(a, shifts))

# print(indep_roll(a, shifts, axis=2))

# print(normal_roll(a, shifts))

# for _ in range(100):
#     a = np.random.randint(0, 10, (2, 3, 4))
#     shifts = np.random.randint(-4, 4, (3,))
#     assert np.all(indep_roll(a, shifts, axis=2) == normal_roll(a, shifts))

# # Benchmark


def benchmark_indep_roll():
    a = np.random.randint(0, 10, (10000, 3, 4))
    shifts = np.random.randint(-4, 4, (3,))
    indep_roll(a, shifts, axis=2)


def benchmark_indep_roll2():
    a = np.random.randint(0, 10, (10000, 3, 4))
    shifts = np.random.randint(-4, 4, (3,))
    indep_roll2(a, shifts)


# def benchmark_normal_roll():
#     a = np.random.randint(0, 10, (10000, 3, 4))
#     shifts = np.random.randint(-4, 4, (3,))
#     normal_roll(a, shifts)


print(timeit.timeit(benchmark_indep_roll, number=10000))
print(timeit.timeit(benchmark_indep_roll2, number=10000))
# print(timeit.timeit(benchmark_normal_roll, number=10000))
