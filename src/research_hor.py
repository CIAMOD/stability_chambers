import math
import numpy as np
from prueba_contfrac import approx_fraction

y = R_rp = [28, 132, 300, 372, 300, 132, 28]
r = len(y) + 1
x = [math.comb(r, rp) for rp in range(1, r)]

print(x)
print(y)

degree = 3

# Fit polynomial.
coefficients = np.polyfit(x, y, degree)
print(coefficients)

den = approx_fraction(coefficients[0])[1]

print(
    f"1 / {den} * ("
    + " + ".join(
        [
            f"{a*den//b} * r^{degree-i}" if degree - i > 0 else f"{a*den//b}"
            for i, (a, b) in enumerate(map(approx_fraction, coefficients))
        ]
    )
    + ")"
)

print(np.polyval(coefficients, x))

int_coefficients = [a * den // b for a, b in map(approx_fraction, coefficients)]

# Check the polynomial.
assert all(
    np.isclose(np.polyval(int_coefficients, x_i) / den, y_i, atol=1e-10)
    for x_i, y_i in zip(x, y)
)

# Plot the data.
# import matplotlib.pyplot as plt

# plt.plot(x, y, "o")
# plt.plot(x, np.polyval(coefficients, x))
# plt.show()
