import itertools
import math

import numpy as np

INT_DTYPE = np.int16
INT_BYTES = INT_DTYPE().itemsize

FLOAT_DTYPE = np.float64
FLOAT_BYTES = FLOAT_DTYPE().itemsize


# montecarlo, utils
def calculate_S(n, r, add_trivial_cases=False):
    """
    Calculates S(n,r) for a given n and r.
    S(n, r) = sum_{r'=1}^r-1 nchoosek(r, r')^n
    """

    S = 0
    r_choose_rp_pow_n = 1

    for r_prime in range(1, r):
        # Separate multiplication and division to avoid rounding errors
        r_choose_rp_pow_n *= (r - r_prime + 1) ** n
        r_choose_rp_pow_n /= r_prime**n
        S += r_choose_rp_pow_n

    # Add trivial cases r' = 0 and r' = r
    if add_trivial_cases:
        S += 2

    return int(S)


# montecarlo, plots
def get_random_alpha_matrices(n_alphas: int, n: int, r: int, make_epsilons=True):
    """
    Generate n_alphas random alpha matrices.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    n_alphas : int
        Number of random alpha matrices to generate

    Returns
    -------
    alphas : np.ndarray
        Array of shape (n_alphas, n, r) containing the random alpha matrices.
    """

    # Random numbers between [0, 1)
    alphas = np.random.uniform(size=(n_alphas, n, r))
    if make_epsilons:
        alphas[:, :, 0] = 0

    # sort the alpha matrices
    alphas = np.sort(alphas, axis=2)

    return alphas


# utils, plots
def generate_admissible_matrices_fixed_r_prime(
    n: int, r: int, r_prime: int, remove_even_symetry: bool = False
):
    """
    Generate all possible admissible matrices of shape (n, r) with a fixed
    sum of the first row.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    r_prime : int
        Sum of the first row of the admissible matrix

    Returns
    -------
    N_rp : Iterator[np.ndarray]
        All (r choose r')^n admissible matrices of shape (n, r) for a fixed
        r'.
    """

    # Generate all r choose r' combinations
    combs = itertools.combinations(range(r), r_prime)

    # Generate all possible variations with repetitions of the combinations
    variations = itertools.product(combs, repeat=n)

    N = math.comb(r, r_prime) ** n

    # Fill the admissible matrices
    for i, variation in enumerate(variations):
        if remove_even_symetry and r == 2 * r_prime and i >= N // 2:
            return
        # Generate the admissible matrix from the variation
        n_ = np.zeros((n, r), dtype=int)
        for i in range(n):
            for j in variation[i]:
                n_[i, j] = 1

        # Yield the admissible matrix
        yield n_


# graphs
def get_efficient_N_chunk_size(n, r, n_alphas):
    """
    Find the number of N chunks that maximaze the memory usage
    and minimize the time.
    Returns
    -------
    N_chunk_size : int
    """
    # Maximum memory usage of a M_chunk (M vectors for a given chunk of alpha matrices)
    MAX_MEM_USAGE_TOTAL_BYTES = 500_000_000

    S = calculate_S(n, r)

    mem_usage = n_alphas * S * FLOAT_BYTES

    if mem_usage <= MAX_MEM_USAGE_TOTAL_BYTES:
        return S
    else:
        return math.floor(MAX_MEM_USAGE_TOTAL_BYTES / (n_alphas * FLOAT_BYTES))


# montecarlo, utils
def generate_admissible_matrices_fixed_r_prime_chunks(
    n: int, r: int, r_prime: int, chunk_size: int
):
    """
    Generate all possible admissible matrices of shape (n, r) with a fixed
    sum of the first row.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    r_prime : int
        Sum of the first row of the admissible matrix

    Returns
    -------
    N_rp : Iterator[np.ndarray]
        A chunk of admissible matrices of shape (S_rp_chunk, n, r) that do not
        exceed the maximum memory usage in MB.
    """
    S_rp = math.comb(r, r_prime) ** n  # Number of admissible matrices with fixed r'

    # Calculate the number of chunks
    n_chunks = math.ceil(S_rp / chunk_size)

    # Generate all r choose r' combinations
    combs = itertools.combinations(range(r), r_prime)

    # Generate all possible variations with repetitions of the combinations
    variations = itertools.product(combs, repeat=n)

    # FILL UP N-1 CHUNKS
    N_chunk = np.zeros((chunk_size, n, r), dtype=INT_DTYPE)

    # Fill the admissible matrices
    n_count = 0
    for _ in range((n_chunks - 1) * chunk_size):
        # Get the next variation
        variation = next(variations)

        # Generate the admissible matrix from the variation
        for i in range(n):
            for j in variation[i]:
                N_chunk[n_count, i, j] = 1

        n_count += 1

        # If the chunk is full, yield it and reset it
        if n_count == chunk_size:
            yield N_chunk
            n_count = 0
            N_chunk.fill(0)

    # FILL UP THE LAST CHUNK
    last_chunk_size = S_rp - (n_chunks - 1) * chunk_size
    N_chunk = np.zeros((last_chunk_size, n, r), dtype=INT_DTYPE)
    n_count = 0
    for variation in variations:
        # Generate the admissible matrix from the variation
        for i in range(n):
            for j in variation[i]:
                N_chunk[n_count, i, j] = 1

        n_count += 1

    yield N_chunk


# montecarlo, utils
def calculate_M_fast_tensorized_decimal(
    r: int, alphas: np.ndarray, d: int, N_chunk: np.ndarray, r_prime: int
):
    """
    Calculate M(r, alpha, d, n_) faster by avoiding checks and unnecessary calculations.
    Tensorized.

    Parameters
    ----------
    r : int
        Rank of the matrix
    alphas : np.ndarray
        Weight system tensor of shape (n_alphas, n, r)
    d : int
        Degree of the bundle
    N_hats : np.ndarray
        Admissible matrices tensor of shape (S_rp_chunk, n, r)
    r_prime : int
        Sum of any row of n_

    Returns
    -------
    M : np.ndarray
        Array of shape (n_alphas, S_rp_chunk) containing the M values for each
        alpha matrix and admissible matrix.
    """
    alpha_sum = np.sum(alphas, axis=(1, 2)).reshape((alphas.shape[0], 1))
    alpha_tdot_N = np.tensordot(alphas, N_chunk, axes=([1, 2], [1, 2]))

    return (r_prime * (d + alpha_sum) - r * alpha_tdot_N) / r


# graphs
def calculate_M_vector(
    alphas: np.ndarray, d: int, max_N_chunk_size: int = None, as_float: bool = False
):
    """
    Calculate the M vector for the given alpha matrices.

    Parameters
    ----------
    alpha : np.ndarray
        Weight system tensor of shape (n_alphas, n, r)
    d : int
        Degree of the bundle
    max_N_chunk_size : int, optional
        Maximum size of the N chunks to use, by default None
    as_float : bool, optional
        Whether to return the M values as floats, by default False

    Returns
    -------
    M : np.ndarray
        Array of shape (n_alphas, S) containing the M values for each alpha matrix and
    """

    max_N_chunk_size = max_N_chunk_size or 1000

    # Add batch dimension to alpha
    if len(alphas.shape) == 2:
        alphas = np.expand_dims(alphas, axis=0)

    n_alphas, n, r = alphas.shape

    # Create empty M vector
    S = calculate_S(n, r)
    M = np.zeros((n_alphas, S), dtype=FLOAT_DTYPE if as_float else INT_DTYPE)

    index = 0
    for r_prime in range(1, r):
        for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(
            n, r, r_prime, max_N_chunk_size
        ):
            N_chunk_size = N_chunk.shape[0]
            M[:, index : index + N_chunk_size] = calculate_M_fast_tensorized_decimal(
                r, alphas, d, N_chunk, r_prime
            ).squeeze()
            if not as_float:
                M[:, index : index + N_chunk_size] = np.floor(
                    M[:, index : index + N_chunk_size]
                )

            index += N_chunk_size
    return M


# graphs
def unhash_alpha_matrix(alpha_hash: bytes, n: int, r: int):
    """
    Calculate the alpha matrix from its hash.

    Parameters
    ----------
    alpha_hash : bytes
        Hash of the alpha matrix.

    Returns
    -------
    alpha : np.ndarray
        Array of shape (n, r) containing the alpha matrix.
    """
    return np.frombuffer(alpha_hash, dtype=FLOAT_DTYPE).reshape((n, r))


# utils
def get_plane_intercept_bounds(w: np.ndarray) -> tuple[int, int]:
    """
    Calculate the lower and upper bounds of the intercept of a plane, so that
    the plane intersects with the simplex.

    Parameters
    ----------
    w : np.ndarray
        Normal vector of the plane. Shape (n, r)

    Returns
    -------
    tuple[int, int]
        Lower and upper bounds of the intercept.
    """
    w = w[:, ::-1]
    cumsums = np.cumsum(w, axis=1)

    lower_bound = cumsums.min(axis=1, initial=0).sum()
    upper_bound = cumsums.max(axis=1, initial=0).sum()

    return lower_bound, upper_bound


# tree
def get_planes(n: int, r: int, d: int, use_epsilons=False) -> list[tuple]:
    """
    Find all planes that intersect with the simplex.

    Returns:
    --------
    planes : list[tuple]
        List of all normal vectors and its possible intercepts.
    """
    planes = []
    for r_prime in range(1, r // 2 + 1):  # Remove the odd symmetry
        new_planes = []
        for n_ in generate_admissible_matrices_fixed_r_prime(
            n,
            r,
            r_prime,
            True,  # Remove even symetry
        ):
            if use_epsilons:
                n_ = n_[:, 1:]

            # Normal vector
            v = r_prime - r * n_.flatten()
            lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
            ks = [kp for kp in range(lower + 1, upper) if (kp + r_prime * d) % r == 0]

            if len(ks) > 0:
                new_planes.append((v, ks))

        planes += new_planes

    return planes


def count_planes(n: int, r: int, verbose=False):
    """
    Count the number of different planes that intersect with the simplex.

    Returns:
    --------
    planes : list
        List of all directing vectors and its possible intercepts.
    """
    if verbose:
        print(f"Counting intersecting planes for n={n}, r={r}")

    n_planes = 0
    for r_prime in range(1, r // 2 + 1):  # Remove the odd symmetry
        if verbose:
            print(f" r_prime={r_prime}")
        n_planes_rp = 0
        for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, True):
            n_ = n_[:, 1:]
            lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
            ks = [kp for kp in range(lower + 1, upper) if kp % r == 0]
            n_planes_rp += len(ks)

        if verbose:
            print(f"    Number of planes: {n_planes_rp}")

        n_planes += n_planes_rp

    if verbose:
        print(f"Found {n_planes} planes in total.")

    return n_planes


def count_planes_efficient(n: int, r: int, S_r_rp_mem: dict = None, verbose=False):
    """
    Count the number of different planes that intersect with the simplex.
    $$W_{n,r}=\left\{
		\begin{array}{ll}
			\sum_{r'=1}^{\lfloor r/2 \rfloor} W_{n,r,r'}             & \text{if } r \text{ is odd}  \\
			\sum_{r'=1}^{r/2 -1} W_{n,r,r'}+ \frac{1}{2} W_{n,r,r/2} & \text{if } r \text{ is even}
		\end{array} \right.,$$
	where
	$$
		W_{n,r,r'}=\frac{1}{r} \binom{r}{r'}^{n-1} (n S_{r,r'}-\binom{r}{r'}gcd(r,r'))
	$$
	and
	$$S_{r,r'}=\sum_{\bar{n}\in \Omega_{1,r,r'}} (u_{\bar{n}}-l_{\bar{n}}).$$

    l and u are plane intercept bounds.

    Use a dictionary to store precomputed S_r_rp values.

    Returns:
    --------
    planes : list
        List of all directing vectors and its possible intercepts.
    """
    if verbose:
        print(f"Counting intersecting planes for n={n}, r={r}")

    n_planes = 0
    for r_prime in range(1, r // 2 + 1):
        if verbose:
            print(f" r_prime={r_prime}")

        # Calculate S_r_rp if not provided
        if S_r_rp_mem is not None and (r, r_prime) in S_r_rp_mem:
            S_r_rp = S_r_rp_mem[(r, r_prime)]
        else:
            S_r_rp = 0
            for n_ in generate_admissible_matrices_fixed_r_prime(
                n=1, r=r, r_prime=r_prime, remove_even_symetry=False
            ):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                S_r_rp += int(upper - lower)
            if S_r_rp_mem is not None:
                S_r_rp_mem[(r, r_prime)] = S_r_rp

        gcd_r_rp = math.gcd(r_prime, r)
        r_choose_rp = math.comb(r, r_prime)
        W_n_r_rp = (r_choose_rp ** (n - 1)) * (n * S_r_rp - r_choose_rp * gcd_r_rp) // r

        # If r is even and r' = r/2, divide by 2
        if r % 2 == 0 and r_prime == r // 2:
            W_n_r_rp //= 2

        if verbose:
            print(f"    Number of planes: {W_n_r_rp}")

        n_planes += W_n_r_rp

    return n_planes


def print_planes(n: int, r: int, d: int, use_epsilons=False) -> list[tuple]:
    """
    Find all planes that intersect with the simplex.

    Returns:
    --------
    planes : list[tuple]
        List of all normal vectors and its possible intercepts.
    """
    planes = []
    for r_prime in range(1, r):  # // 2 + 1):  # Remove the odd symmetry
        print(f"Finding planes for n={n}, r={r}, r_prime={r_prime}")
        new_planes = []
        for n_ in generate_admissible_matrices_fixed_r_prime(
            n,
            r,
            r_prime,
            False,  # Remove even symetry
        ):
            if use_epsilons:
                n_ = n_[:, 1:]

            # Normal vector
            v = r_prime - r * n_.flatten()
            lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
            ks = [kp for kp in range(lower + 1, upper) if (kp + r_prime * d) % r == 0]

            if len(ks) > 0:
                new_planes.append((v, ks))

        for v, ks in new_planes:
            print(f"  w: {v}, intercepts: {ks}")

        planes += new_planes

    return planes


def explore_intercept_bounds(n: int, r: int, verbose=False, remove_symmetry=True):
    """ """
    print(f"Exploring intercept bounds for n={n}, r={r}")

    for r_prime in range(1, r // 2 + 1 if remove_symmetry else r):
        print(f"r_prime={r_prime}")
        n_planes = 0
        n_families_rp = 0
        intercepts = {}
        n_central = 0
        for n_ in generate_admissible_matrices_fixed_r_prime(
            n, r, r_prime, remove_symmetry
        ):
            original_n_ = n_.copy()
            n_ = n_[:, 1:]
            lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
            ks = tuple(kp for kp in range(lower + 1, upper) if kp % r == 0)
            n_planes += len(ks)
            if verbose:
                color_start = "\033[92m" if ks else "\033[91m"
                color_end = "\033[0m"
                print(f"\n{original_n_}\t({color_start}{lower}, {upper}{color_end})")
            if ks:
                n_families_rp += 1
                intercepts[ks] = intercepts.get(ks, 0) + 1
                n_central += bool(0 in ks)

        print(
            f"  Number possible families for r'={r_prime}: {math.comb(r, r_prime) ** n}"
        )
        print(f"  Number of families for r'={r_prime}: {n_families_rp}")
        print(f"  Intercepts for r'={r_prime}: {intercepts}")
        print(
            f"  Number of central planes for r'={r_prime}: {n_central} ({n_central / n_planes * 100:.2f}%)"
        )


def explore_intercept_bounds_mod_r_n1_rp(max_r: int, verbose=False):
    """ """
    n = 1

    U_r_rp_k, L_r_rp_k = {}, {}
    for r in range(2, max_r + 1):
        if verbose:
            print(f"Counting bounds for n={n}, r={r}")

        U_r_rp_k[r], L_r_rp_k[r] = {}, {}
        for r_prime in range(1, r):
            U_r_rp_k[r][r_prime], L_r_rp_k[r][r_prime] = [0] * r, [0] * r
            for n_ in generate_admissible_matrices_fixed_r_prime(n, r, r_prime, False):
                n_ = n_[:, 1:]
                lower, upper = get_plane_intercept_bounds(r_prime - r * n_)
                lower, upper = lower, upper  # Open interval
                L_r_rp_k[r][r_prime][lower % r] += 1
                U_r_rp_k[r][r_prime][upper % r] += 1

            # Assert my calculations
            gcd_r_rp = math.gcd(r_prime, r)
            r_choose_rp = math.comb(r, r_prime)
            for k in range(r):
                assert L_r_rp_k[r][r_prime][k] == (
                    r_choose_rp / r * gcd_r_rp if k % gcd_r_rp == 0 else 0
                )
                assert U_r_rp_k[r][r_prime][k] == (
                    r_choose_rp / r * gcd_r_rp if k % gcd_r_rp == 0 else 0
                )

        if verbose:
            for r_prime in range(1, r):
                print(f"r={r}, r_prime={r_prime}")
                print(f"L_k:", L_r_rp_k[r][r_prime])
                print(f"U_k:", U_r_rp_k[r][r_prime])


def S_r_rp(r: int, rp: int):
    """
    For each n_, get the intercept bounds and sum them up. Return the difference
    between sum l_n_ and sum u_n_.
    """

    S = 0
    for n_ in generate_admissible_matrices_fixed_r_prime(1, r, rp, False):
        lower, upper = get_plane_intercept_bounds(rp - r * n_)
        S += upper - lower

    return S


def chamber_bounds(n: int, r: int, n_planes: int):
    return n_planes + 1, sum(math.comb(n_planes, i) for i in range(n * r + 1))


def lower_bound_chambers(n: int, r: int):
    """
    Calculate the lower bound of the number of chambers given n, r
    """
    # Get all planes
    planes = get_planes(n, r, 0, use_epsilons=False)
    print(planes)
    n_planes_rpgt1 = sum(len(ks) for v, ks in planes if v[0] % r > 1)
    n_planes_rp1 = sum(len(ks) for v, ks in planes if v[0] % r == 1)
    print(
        f"n={n}, r={r}: n_planes_rp>1 = {n_planes_rpgt1}, n_planes_rp=1 = {n_planes_rp1}"
    )
    input("Press Enter to continue...")
    return sum(math.comb(n_planes_rp1, i) for i in range(n * r + 1)) + 0


if __name__ == "__main__":
    # Admissible matrices
    # n, r, r_prime = 1, 3, 1
    # print(list(generate_admissible_matrices_fixed_r_prime(n, r, 1, True)))
    # print(list(generate_admissible_matrices_fixed_r_prime(n, r, 2, True)))
    # bounds = get_plane_intercept_bounds(np.array([[-1], [-1], [1]]))
    # print(bounds)

    n, r, d = 2, 3, 0
    planes = get_planes(n, r, d, use_epsilons=True)
    print(len(planes))
    for plane in planes:
        print(plane)

    # for n in range(1, 9):
    #     ms = [
    #         count_planes(n=n, r=r, verbose=False)
    #         for r in range(2, max(3, 10 - 2 * (n - 1)))
    #     ]
    #     print(
    #         f"n={n}: ",
    #         [(m**2 + 3 * m + 2) // 2 for m in ms],
    #     )

    # nplanes = np.array([0, 1, 3, 11, 21, 65, 129])
    # nc = np.array([1, 2, 4, 14, 80, 1296, 76724])
    # # nplanes = nplanes[:-1]
    # # nc = nc[:-1]
    # ubound = lambda m: (m**2 + 3 * m + 2) // 2
    # # Plot points and the upper bound function
    # import matplotlib.pyplot as plt

    # plt.plot(nplanes, nc, "bo", label="chambers per planes")
    # plt.plot(nplanes, nc, "r-", label="chambers per planes")
    # # plt.plot(nplanes, ubound(nplanes), "r--", label="upper bound")
    # plt.xlabel("Number of planes")
    # plt.ylabel("Number of chambers")
    # # plt.yscale("log")
    # plt.legend()
    # plt.grid()
    # plt.show()

    # plt.plot(nplanes, nc, "bo", label="chambers per planes")
    # plt.plot(nplanes, nc, "r-", label="chambers per planes")
    # # plt.plot(nplanes, ubound(nplanes), "r--", label="upper bound")
    # plt.xlabel("Number of planes")
    # plt.ylabel("Number of chambers")
    # plt.yscale("log")
    # plt.legend()
    # plt.grid()
    # plt.show()

    # # try fitting a sub-exponential function to the data
    # from scipy.optimize import curve_fit

    # def func(x, p):
    #     return np.power(2, x**p)

    # popt, pcov = curve_fit(func, nplanes, nc, p0=(0.5,))
    # print("Fitted parameters:", popt)
    # plt.plot(nplanes, nc, "bo", label="chambers per planes")
    # plt.plot(nplanes, func(nplanes, *popt), "r--", label="fitted curve")
    # plt.xlabel("Number of planes")
    # plt.ylabel("Number of chambers")
    # plt.yscale("log")
    # plt.legend()
    # plt.grid()
    # plt.show()

    # count_bounds_mod_r_n1_rp(25, verbose=True)
    # count_ranges_n1(20, verbose=True)

    # for n in range(1, 8 + 1):
    #     print(
    #         f"n={n}: {[count_planes(n, r, False) for r in range(2, max(3, 1
    # 0-2*n+2))]}"
    #     )
    # print("Lower bound")
    # for n in range(1, 8):
    #     print(
    #         f"n={n}: {[chamber_bounds(n,r,count_planes(n, r, False))[0] for r in range(2, max(3, 10-2*n+1))]}"
    #     )

    # print("Upper bound")
    # for n in range(1, 8):
    #     print(
    #         f"n={n}: {[chamber_bounds(n,r,count_planes(n, r, False))[1] for r in range(2, max(3, 10-2*n+1))]}"
    #     )

    # n_planes = count_planes_efficient(1, 2, verbose=True)
    # print(n_planes)

    # count_bounds_mod_r_n1_rp(10, verbose=True)
    # explore_intercept_bounds(1, 23, verbose=False)
    # explore_intercept_bounds_mod_r_n1_rp(max_r=10, verbose=True)
    # for r in range(2, 20):
    #     print(f"r={r}: {[S_r_rp(r, rp) for rp in range(1, r)]}")

    # print_planes(n=2, r=3, d=0, use_epsilons=False)

    # for r in range(2, 10):
    #     lb = lower_bound_chambers(n=1, r=r)
    #     print(f"n=1, r={r}: lower bound chambers = {lb}")

    # n_planes = count_planes(8, 5, verbose=True)
    # print(n_planes)
    # n_planes = count_planes_efficient(10, 5, verbose=True)
    # print(n_planes)

    # Compute all plane numbers for n in 1,12 and r i 2,12 into a dict
    # plane_counts = {}
    # for n in range(1, 21):
    #     plane_counts[n] = {}
    #     for r in range(2, 12):
    #         plane_counts[n][r] = count_planes_efficient(n, r)

    # print(plane_counts)
    # print(
    #     calculate_M_vector(
    #         np.array(
    #             [
    #                 [0, 1 / 4 + 0.013, 1 / 2, 3 / 4 + 0.013],
    #                 [0, 1 / 4 + 0.021, 1 / 2, 3 / 4 + 0.021],
    #             ]
    #         ),
    #         d=0,
    #     )
    # )
    # i = 1
    # for r_prime in range(1, 4):
    #     for n_ in generate_admissible_matrices_fixed_r_prime(2, 4, r_prime):
    #         print(f"i={i}")
    #         print(n_)
    #         i += 1
