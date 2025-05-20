import numpy as np
import itertools
from random import random

from time import perf_counter
from matplotlib import pyplot as plt
from tqdm import tqdm
import os

try:
    from src.utils import *
except:
    from utils import *

OUT_FOLDER = "./data/montecarlo"


def generate_random_alpha_chunks(
    n_alphas: int, n: int, r: int, chunk_size: int, make_epsilons: bool = True
):
    """
    Generate n_alphas random alpha matrices in chunks to avoid memory overflow.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    n_alphas : int
        Number of random alpha matrices to generate
    n_chunks : int
        Number of chunks to generate

    Returns
    -------
    Iterator[np.ndarray]
        Iterator of alpha matrices chunks of shape (chunk_size, n, r) containing the
        random alpha matrices.
    """

    assert 0 < n_alphas
    assert 0 < n and 1 < r
    assert 0 < chunk_size <= n_alphas

    n_chunks = math.ceil(n_alphas / chunk_size)

    # Generate N-1 chunks
    for _ in range(n_chunks - 1):
        yield get_random_alpha_matrices(chunk_size, n, r, make_epsilons)

    # Last chunk
    yield get_random_alpha_matrices(
        n_alphas - (n_chunks - 1) * chunk_size, n, r, make_epsilons
    )


def get_rel_vols_plot(n: int, r: int, n_alphas: int, chambers: list):
    """
    Relative volume of the chambers plot. Used to visually
    identify clusters of chambers.
    """

    fig = plt.figure()

    vols = [chambers[0][chamber]["count"] / n_alphas for chamber in chambers[0]]
    max_vol = max(vols)
    vols = [vol / max_vol for vol in vols]
    plt.plot(
        vols,
        [0.5 + (2 * random() - 1) / 4 for _ in range(len(vols))],
        "o",
        label=f"n_chambers: {len(chambers[0])}",
        # Size of the points
        markersize=5,
    )
    plt.title(f"n: {n}, r: {r}")
    plt.xlabel("Relative Volume")
    plt.ylabel("Chambers")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend(loc="upper left")

    return fig


def get_efficient_chunk_sizes(n, r, n_alphas):
    """
    Find the number of alpha and N chunks that maximaze the memory usage
    and minimize the time.
    Returns
    -------
    tuple:
        alpha_chunk_size : int
        N_chunk_size : int
    """
    # Maximum memory usage of a M_chunk (M vectors for a given chunk of alpha matrices)
    MAX_MEM_USAGE_TOTAL_BYTES = 500_000_000

    S = calculate_S(n, r)

    if S == 0:
        return 1, 1

    # Check if single M vector exceeds the memory capacity
    assert (
        S * FLOAT_BYTES <= MAX_MEM_USAGE_TOTAL_BYTES
    ), f"A single M vector exceeds the memory capacity: {(S * FLOAT_BYTES) // 1000000} > {MAX_MEM_USAGE_TOTAL_BYTES//1000000} MB"

    MAX_MEM_USAGE_PER_CHUNK_BYTES = 100_000_000

    # Fill a chunk with 100Mb resembling a square matrix as much as possible.
    x = math.floor(math.sqrt(MAX_MEM_USAGE_PER_CHUNK_BYTES / FLOAT_BYTES))
    if x > min(n_alphas, S):
        x = min(n_alphas, S)

        mem_usage_square_bytes = x**2 * FLOAT_BYTES
        free_mem_usage_bytes = MAX_MEM_USAGE_PER_CHUNK_BYTES - mem_usage_square_bytes

        if x == n_alphas:
            alpha_chunk_size = x
            extra_size = min(
                S - x,
                math.floor(free_mem_usage_bytes / (x * FLOAT_BYTES)),
            )
            N_chunk_size = x + extra_size
            return alpha_chunk_size, N_chunk_size
        else:
            N_chunk_size = x
            extra_size = min(
                n_alphas - x,
                math.floor(free_mem_usage_bytes / (N_chunk_size * FLOAT_BYTES)),
            )
            alpha_chunk_size = x + extra_size
            return alpha_chunk_size, N_chunk_size
    else:
        return x, x


def min_bound_chambers_chunks_N_alphas(
    n: int,
    r: int,
    d: int,
    n_alphas: int = 1000,
    max_alpha_chunk_size: int = 1,
    max_N_chunk_size: int = 1,
    verbose: bool = False,
) -> tuple[int, dict]:
    """
    Count the number of chambers for a given n, r, d and n_alphas
    with a Monte Carlo approach. This gives a minimum bound of the number of chambers.

    Parameters
    ----------
    n : int
        Number of points
    r : int
        Rank of the matrix
    d : int
        Degree of the bundle
    n_alphas : int
        Number of random alpha matrices to generate
    alphas_chunks : int
        Number of chunks to generate for the alpha matrices
    N_chunks : int
        Maximum size of the chunks for the admissible matrices
    verbose : bool
        Print progress

    Returns:
    --------
    n_chambers : int
        Number of chambers
    chambers : dict
        Dictionary containing the chambers. The keys are the M vectors hashes and the values
        are the alpha matrices belonging to each chamber.
    """
    # Parameters check
    assert n is not None and n > 0
    assert r is not None and r > 0
    assert d is not None and 0 <= d < r

    # Calculate the size of the M vector
    S = calculate_S(n, r)

    if S == 0:
        return 1, {}

    assert n_alphas is not None and 0 < n_alphas
    assert max_alpha_chunk_size is not None and 0 < max_alpha_chunk_size <= n_alphas
    assert max_N_chunk_size is not None and 0 < max_N_chunk_size <= S

    if verbose:
        print(f"Bombing n: {n}, r: {r}, d: {d}")

    # Initialize the dictionary of chambers
    chambers = {}

    # Generate all possible admissible matrices
    cum_alpha_chunks_size = 0
    for alpha_chunk in generate_random_alpha_chunks(
        n_alphas, n, r, max_alpha_chunk_size
    ):
        # Get the size of the chunk
        alpha_chunk_size = alpha_chunk.shape[0]

        # Initialize M chunk of alphas
        M_chunk = np.zeros((alpha_chunk_size, S), dtype=FLOAT_DTYPE)

        cum_chunks_size = 0
        for r_prime in range(1, r):
            for N_chunk in generate_admissible_matrices_fixed_r_prime_chunks(
                n, r, r_prime, max_N_chunk_size
            ):
                # Calculate the M chunk for the admissible matrices and the alpha matrices
                M_chunk_chunk = calculate_M_fast_tensorized_decimal(
                    r, alpha_chunk, d, N_chunk, r_prime
                )

                # Get the size of the chunk
                N_chunk_size = M_chunk_chunk.shape[1]

                # Add the M values to the M matrix
                M_chunk[:, cum_chunks_size : cum_chunks_size + N_chunk_size] = (
                    M_chunk_chunk
                )

                # Add the size of the chunk to the cumulative size
                cum_chunks_size += N_chunk_size

        # Add the unique non-degenerate M vectors hash to the chambers dictionary
        out = np.zeros((S,), dtype=INT_DTYPE)
        for i, m_dec in enumerate(M_chunk):
            np.floor(m_dec, out=out, casting="unsafe")
            m_hash = out.tobytes()
            if m_hash not in chambers:
                chambers[m_hash] = {
                    "representative": alpha_chunk[i].tobytes(),
                    "count": 1,
                }
            else:
                chambers[m_hash]["count"] += 1

        # Print the progress as percentage of alpha matrices processed
        cum_alpha_chunks_size += alpha_chunk_size
        if verbose:
            progress = cum_alpha_chunks_size / n_alphas
            progress_bar = "["
            for i in range(1, 21):
                if progress >= i / 20:
                    progress_bar += "#"
                else:
                    progress_bar += " "
            progress_bar += "]" + f" {progress * 100:.3f}%"
            print(f"{progress_bar} | Found {len(chambers):_} chambers!", end="\r")

    if verbose:
        print(f"{progress_bar} | Found {len(chambers):_} chambers!")

    return len(chambers), chambers


def min_bound_chambers(
    ns: int | list[int],
    rs: int | list[int],
    ds: int | list[int] | None,
    n_alphas: int,
    out_filename: str = None,
    save_plots: bool = False,
    verbose: bool = False,
) -> None:
    """
    For each n, r, d bomb chamber to find the minimum number of chambers.
    Write the results to a csv file.

    Parameters
    ----------
    ns : int | list[int]
        Number of points
    rs : int | list[int]
        Rank of the matrix
    ds : int | list[int] | None
        Degree of the bundle. If None, it will be calculated for all possible values.
    n_alphas : int
        Number of random alpha matrices to generate
    out_filename : str
        Output file name

    Returns
    -------
    None
    """
    ns = [ns] if isinstance(ns, int) else list(ns)
    rs = [rs] if isinstance(rs, int) else list(rs)
    ds = [ds] if isinstance(ds, int) else ds

    # Check parameters
    assert min(ns) > 0
    assert min(rs) > 1
    assert ds is None or (min(ds) >= 0 and max(ds) < min(rs))
    assert n_alphas is not None and 0 < n_alphas

    # Check if data folder exists
    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    # Set the output file name
    if out_filename is None:
        ns_pretty = ns if len(ns) > 1 else ns[0]
        rs_pretty = rs if len(rs) > 1 else rs[0]
        ds_string = "" if ds is None else f"_d{list(ds) if len(ds)>1 else ds[0]}"
        out_filename = (
            f"min_chambers_n{ns_pretty}_r{rs_pretty}{ds_string}_n_alphas_{n_alphas}.csv"
        )

    # Check if the output file already exists
    out_path = os.path.join(OUT_FOLDER, out_filename)
    if os.path.exists(out_path):
        print("WARNING: The output file already exists. Results will not be saved.")
        out_path = None

    # For each n, r, d bomb chamber to find the minimum number of chambers
    data_list: list[tuple] = []
    total_time = 0
    for n, r in itertools.product(ns, rs):
        chambers_counts = []
        chambers_lists = []
        start = perf_counter()
        pbar = tqdm(
            range(r) if ds is None else ds,
            total=len(ds) if ds is not None else r,
            desc=f"n = {n}, r = {r}",
        )
        for d in pbar:
            max_alpha_chunk_size, max_N_chunk_size = get_efficient_chunk_sizes(
                n, r, n_alphas
            )

            n_chambers, chambers = min_bound_chambers_chunks_N_alphas(
                n, r, d, n_alphas, max_alpha_chunk_size, max_N_chunk_size
            )
            chambers_counts.append(n_chambers)
            chambers_lists.append(chambers)

        elapsed_time = perf_counter() - start

        # Write the results to the output file
        data_list.append((n, r, chambers_counts, elapsed_time))
        if verbose:
            print(
                f"n: {n}, r: {r}, n_chambers: {chambers_counts}, time: {elapsed_time:.2f} s"
            )

        # Plot the chambers relative volumes
        if save_plots:
            fig = get_rel_vols_plot(n, r, n_alphas, chambers_lists)
            plot_path = os.path.join(OUT_FOLDER, f"rel_vols_n{n}_r{r}_{n_alphas}.png")
            fig.savefig(plot_path)
            plt.close(fig)

        total_time += elapsed_time

    # write the data to the output file
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write("n,r,n_chambers,time\n")
            for data in data_list:
                f.write(f"{data[0]},{data[1]},{data[2]},{data[3]:.2f}\n")

    print(f"Total time: {total_time:.2f} s")


# graphs
def get_chamber_dicts_montecarlo(n: int, r: int, n_alphas: int) -> tuple[dict, dict]:
    """
    Return the chamber dictionary mapping (alpha_hash, d) to M_hash bytes
    and the one mapping (M_hash, d) tuples to alpha_hash bytes using a Monte Carlo approach.
    """

    max_alpha_chunk_size, max_N_chunk_size = get_efficient_chunk_sizes(n, r, n_alphas)

    alpha_to_M: dict[tuple[bytes, int], bytes] = {}
    M_to_alpha: dict[tuple[bytes, int], bytes] = {}

    for d in range(r):
        _, chambers = min_bound_chambers_chunks_N_alphas(
            n, r, d, n_alphas, max_alpha_chunk_size, max_N_chunk_size
        )

        for m_hash in chambers:
            alpha_hash = chambers[m_hash]["representative"]
            alpha_to_M[(alpha_hash, d)] = m_hash
            M_to_alpha[(m_hash, d)] = alpha_hash

    return alpha_to_M, M_to_alpha


def main():
    n, r, d = 3, 2, None
    n_alphas = 10000
    chambers_dict = min_bound_chambers(n, r, d, n_alphas, show_plots=True, verbose=True)
    print(chambers_dict)
    # pprint(chambers_dict, width=143)


if __name__ == "__main__":
    main()

    # cProfile.run("main()", sort="cumulative")
