# Calculate nth roots of unity

import numpy as np
from math import gcd, comb
from utils import S_r_rp


def U_rp_k(r, rp, k):
    return 0 if k % gcd(r, rp) != 0 else gcd(r, rp) * comb(r, rp) / r


def sumuk(r, rp):
    w_r = np.exp(2j * np.pi / r)
    s = 0
    for m in range(r):
        s_m = 0
        # print(f"{m=}")
        for k in range(r):
            s_m += U_rp_k(r, rp, k) * w_r ** (m * k)
            # s_m += w_r ** (m * k) if k % gcd(r, rp) == 0 else 0
            # print(f"\t{k=}: {U_rp_k(r, rp, k)} * {np.round(w_r ** (m * k),10)}")
        s += s_m
        # print(f"{np.round(s_m, 10)}, ({r//gcd(r,rp) if m%(r//gcd(r,rp))==0 else 0})")
        # print(f"Real:", int(np.round(s_m.real, 10)))
        # assert np.isclose(s_m.imag, 0)
        # assert int(np.round(s_m.real, 10)) == (
        #     r // gcd(r, rp) if m % (r // gcd(r, rp)) == 0 else 0
        # )

    return s


def W_n_r_rp(n, r, rp):
    t1 = n * comb(r, rp) ** (n - 1) * S_r_rp(r, rp)
    t2 = comb(r, rp) ** n * gcd(r, rp)
    return (t1 - t2) / r


def W_n_r_rp(n, r, rp):
    t1 = n * S_r_rp(r, rp)
    t2 = comb(r, rp) * gcd(r, rp)
    return comb(r, rp) ** (n - 1) / r * (t1 - t2)


def W_n_r(n, r):
    return (
        sum(W_n_r_rp(n, r, rp) for rp in range(1, r // 2 + 1))
        if r % 2 == 1
        else sum(W_n_r_rp(n, r, rp) for rp in range(1, r // 2))
        + W_n_r_rp(n, r, r // 2) / 2
    )


# r = 12
# rp = 3
# print([U_rp_k(r, rp, k) for k in range(r)])

# print(sumuk(r, rp))

# for r in range(2, 30):
#     for rp in range(r):
#         sumuk(r, rp)


# print(W_n_r(8, 4))
for n in range(1, 8):
    print([W_n_r(n, r) for r in range(2, 12 - n + 1)])
