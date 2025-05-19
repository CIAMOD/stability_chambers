import math

import numpy as np
from prueba_contfrac import approx_fraction


def f_rp2(r):
    term1 = 2 * math.comb(r, 3)
    term2 = math.comb(r + 1, 3) / 4 if r % 2 == 1 else (r + 1) * r * (r - 2) / 24

    return term1 + term2


def f_rp3(r):
    rp = 3
    base = rp * math.comb(r, rp + 1)

    pp = 0
    for s1 in range((r - rp) // rp + 1, r - rp + 1):
        for s2 in range((r - rp) // rp + 1, r - rp - s1 + 1):
            pp += (r - rp - s1 - s2 + 1) * ((s1 + s2) * rp - 2 * (r - rp))

    pn = 0
    for s1 in range((r - rp) // rp + 1, r - rp + 1):
        for s2 in range(0, min(r - rp - s1, (r - rp) // rp) + 1):
            pn += (r - rp - s1 - s2 + 1) * (s1 * rp - (r - rp))

    np = 0
    for s1 in range(0, (r - rp) // rp + 1):
        for s2 in range((2 * r - (2 + s1) * rp) // rp + 1, r - rp - s1 + 1):
            np += (r - rp - s1 - s2 + 1) * ((s1 + s2) * rp - 2 * (r - rp))

    return base + pp + pn + np

    if r % 3 == 0:
        return r * (17 * r**3 - 90 * r**2 + 135 * r - 54) / 108
    elif r % 3 == 1:
        return r * (17 * r**3 - 90 * r**2 + 39 * r - 74) / 108
    else:
        return r * (17 * r**3 - 90 * r**2 + 39 * r - 70) / 108


def f_rp4(r):
    if r % 4 == 0:
        return r * (71 * r**4 - 632 * r**3 + 1888 * r**2 - 2176 * r + 768) / 1536
    elif r % 4 == 1:
        return r * (71 * r**4 - 632 * r**3 + 1966 * r**2 - 2512 * r + 1107) / 1536
    elif r % 4 == 2:
        return r * (71 * r**4 - 632 * r**3 + 1960 * r**2 - 2464 * r + 1008) / 1536
    else:
        return r * (71 * r**4 - 632 * r**3 + 1966 * r**2 - 2464 * r + 1011) / 1536


for r in range(4, 25):
    print(f_rp4(r))


data = {
    4: 0,
    5: 10,
    6: 48,
    7: 154,
    8: 372,
    9: 837,
    10: 1630,
    11: 2937,
    12: 4896,
    13: 7956,
    14: 12250,
    15: 18240,
    16: 26184,
    17: 37094,
    18: 51084,
    19: 69046,
    20: 91360,
    21: 119910,
    22: 154660,
    23: 197110,
    24: 247740,
    25: 309675,
    26: 382538,
    27: 468639,
    28: 568512,
    29: 686952,
    30: 822990,
    31: 979972,
    32: 1158416,
}


# fit polynomial to data
x = [4 * n + 1 for n in range(1, 8)]
y = [data[xi] for xi in x]

degree = 5

coefficients = np.polyfit(x, y, degree)

den = approx_fraction(coefficients[0])[1]

print(
    " + ".join(
        [
            f"{a*den//b} * r^{degree-i}"
            for i, (a, b) in enumerate(map(approx_fraction, coefficients))
        ]
    )
    + f" / {den}"
)

# Roots of the polynomial
roots = np.roots(coefficients)
print(roots)

# Plot
# import matplotlib.pyplot as plt

# plt.scatter(x, y)
# plt.scatter(4 * 7 + 0, data[4 * 7 + 0], color="red")
# x = np.linspace(0, 4 * 8 + 1, 100)
# y = np.polyval(coefficients, x)
# plt.plot(x, y)
# plt.show()
