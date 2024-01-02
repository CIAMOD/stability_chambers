import numpy as np
import matplotlib.pyplot as plt
import os


def nchoosek(n, k):
    """
    Calculates the binomial coefficient (n choose k).
    """
    coeff = 1
    for r in range(1, k + 1):
        # Separate multiplication and division to avoid rounding errors
        coeff *= n - r + 1
        coeff /= r
    return int(coeff)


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


def plot_S_fixed_n(n, r_max, log_scale=False):
    """
    Plots S(n, r) for a fixed n and r_max.
    """
    # Calculate S for each r
    rs = list(range(1, r_max + 1))  # With numpy gives numerical errors WHY?
    S = np.zeros(r_max)
    for i in range(r_max):
        S[i] = calculate_S(n, rs[i], add_trivial_cases=True)

    print(f"S(n={n}, r=1:{r_max})=")
    print(S)

    # Change rs to np array for plotting
    rs = np.arange(1, r_max + 1)

    # Plots
    if log_scale:
        # Fit a line to the log of S
        log_S = np.log(S)
        slope, intercept = np.polyfit(rs, log_S, 1)
        mse = np.mean((log_S - (slope * rs + intercept)) ** 2)

        plt.plot(rs, log_S)
        plt.xlabel("r")
        plt.ylabel("log(S(n, r))")
        plt.title("log(S(n, r)) for n = " + str(n))

        # Plot the slope and intercept
        plt.plot(
            rs,
            slope * rs + intercept,
            label=f"log(S(n={n}, r)) ~ "
            + str(round(intercept, 3))
            + " + "
            + str(round(slope, 3))
            + "r"
            + "\nMSE = "
            + str(round(mse, 3)),
        )
        plt.legend()

        print(f"Slope of log(S(n={n}, r)):      {slope}")
        print(f"Intercept of log(S(n={n}, r)):  {intercept}")
        print(f"MSE of log(S(n={n}, r)):        {mse}")

    else:
        plt.plot(rs, S)
        plt.xlabel("r")
        plt.ylabel("S(n, r)")
        plt.title("S(n, r) for n = " + str(n))


def plot_S_fixed_r(r, n_max, log_scale=False):
    """
    Plots S(n, r) for a fixed r and n_max.
    """
    # Calculate S for each n
    ns = list(range(1, n_max + 1))  # With numpy gives numerical errors WHY?
    S = np.zeros(n_max)
    for i in range(n_max):
        S[i] = calculate_S(ns[i], r, add_trivial_cases=True)

    print(f"S(n=1:{n_max}, r={r})=")
    print(S)

    # Change ns to np array for plotting
    ns = np.arange(1, n_max + 1)

    # Plots
    if log_scale:
        # Fit a line to the log of S
        log_S = np.log(S)
        slope, intercept = np.polyfit(ns, log_S, 1)
        mse = np.mean((log_S - (slope * ns + intercept)) ** 2)

        plt.plot(ns, log_S)
        plt.xlabel("n")
        plt.ylabel("log(S(n, r))")
        plt.title("log(S(n, r)) for r = " + str(r))

        # Plot the slope and intercept
        plt.plot(
            ns,
            slope * ns + intercept,
            label=f"log(S(n, r={r})) ~ "
            + str(round(intercept, 3))
            + " + "
            + str(round(slope, 3))
            + "n"
            + "\nMSE = "
            + str(round(mse, 3)),
        )
        plt.legend()

        print(f"Slope of log(S(n, r={r})):      {slope}")
        print(f"Intercept of log(S(n, r={r})):  {intercept}")
        print(f"MSE of log(S(n, r={r})):        {mse}")

    else:
        plt.plot(ns, S)
        plt.xlabel("n")
        plt.ylabel("S(n, r)")
        plt.title("S(n, r) for r = " + str(r))


def plot_S_3d(r_max, n_max, log_scale=False):
    """
    Plots S(n,r) surface for 1 <= n <= n_max and 1 <= r <= r_max.
    """

    # Create a grid of n and r values
    n = np.arange(1, n_max)
    r = np.arange(1, r_max)
    n, r = np.meshgrid(n, r)

    # Calculate S for each n and r
    S = np.zeros((r_max - 1, n_max - 1))
    for i in range(len(n)):
        for j in range(len(r)):
            S[i, j] = calculate_S(n[i, j], r[i, j], add_trivial_cases=True)

    # Plot the surface
    if log_scale:
        plt.contourf(n, r, np.log(S), 10)
        plt.colorbar(label="log(S(n, r))")
        plt.xlabel("n")
        plt.ylabel("r")
        plt.title("log(S(n, r))")
    else:
        plt.contourf(n, r, S, 10)
        plt.colorbar(label="S(n, r)")
        plt.xlabel("n")
        plt.ylabel("r")
        plt.title("S(n, r)")


if __name__ == "__main__":
    # if not os.path.exists("images"):
    #     os.makedirs("images")

    # ns = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # r_max = 24
    # for n in ns:
    #     plt.figure(figsize=(12, 4))
    #     plot_S_fixed_n(n, r_max, log_scale=True)
    #     plt.savefig(f"images/log_S_fixed_n_{n}.png")
    #     plt.close()

    # rs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # n_max = 24
    # for r in rs:
    #     plt.figure(figsize=(12, 4))
    #     plot_S_fixed_r(r, n_max, log_scale=True)
    #     plt.savefig(f"images/log_S_fixed_r_{r}.png")
    #     plt.close()

    # r_max = 10
    # n_max = 10
    # plt.figure(figsize=(12, 4))
    # plot_S_3d(r_max, n_max, log_scale=True)
    # plt.savefig(f"images/log_S_3d_{r_max}_{n_max}.png")

    # Create a table with S(0<n<6, 1<r<6) values in html for markdown
    r_max = 8
    n_max = 8
    S = np.zeros((n_max, r_max - 1))
    for i in range(len(S)):
        for j in range(len(S[i])):
            S[i, j] = calculate_S(i + 1, j + 2, add_trivial_cases=False)

    # Create the html table
    html_table = "<table>\n"
    html_table += "<tr>\n"
    html_table += "<th></th>\n"
    for r in range(2, r_max + 1):
        html_table += f"<th>r={r}</th>\n"
    html_table += "</tr>\n"
    for n in range(1, n_max + 1):
        html_table += "<tr>\n"
        html_table += f"<th>n={n}</th>\n"
        for r in range(2, r_max + 1):
            html_table += f"<td>{int(S[n-1, r-2])}</td>\n"
        html_table += "</tr>\n"
    html_table += "</table>\n"

    # Print the html table
    print(html_table)
