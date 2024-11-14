import random
import numpy as np
from src.utils import (
    generate_random_alpha_matrices,
    calculate_M_vector,
    generate_admissible_matrices_fixed_r_prime,
    get_r_prime,
    check_valid_alpha,
)


def iterate_dimensions(max_sum: int):
    """
    Iterator for n and r dimensions that sum to max_sum
    """
    for n in range(1, max_sum + 1):
        for r in range(2, max_sum + 1):
            if n + r <= max_sum:
                yield n, r


MAX_SUM = 6
LIMITS = {
    2: 5,
    3: 3,
    4: 2,
    5: 1,
    6: 1,
}

dataset = []
metadata = []

for n, r in iterate_dimensions(MAX_SUM):
    if n == 1 and r == 2:  # Skip this case
        continue
    print(f"n: {n}, r: {r}")
    n_bars = sum(
        (
            list(generate_admissible_matrices_fixed_r_prime(n, r, r_prime, True))
            for r_prime in range(1, r // 2 + 1)
        ),
        [],
    )
    alpha_matrices = generate_random_alpha_matrices(1, n, r)
    M_vectors = calculate_M_vector(alpha_matrices, 0)

    alpha = alpha_matrices[0]
    M = M_vectors[0]

    count = 0
    while count < 2:
        print("TRYING")
        k = np.random.randint(0, len(n_bars))  # random index for n_
        n_ = n_bars[k]  # random n_
        r_prime = get_r_prime(n, r, k)  # r_prime for selected n_
        v = r_prime - r * n_.flatten()  # normal vector
        # intercept: floor(v*alpha + b) = M[k]   (b=kr)
        # v*aplha = r*M[k] + r*eps
        # v*x + b = 0
        print(f"alpha: {alpha}")
        print("v:", v)
        print("b:", b)
        print("k:", k)

        # Intersection between hyperplane and perpendicular line from alpha
        t = (b - np.dot(v, alpha.flatten())) / np.dot(v, v)
        alpha_prime = alpha + t * v.reshape(alpha.shape)
        print(f"t: {t}")
        print(alpha, t * v.reshape(alpha.shape))
        print(f"alpha_prime: {alpha_prime}")

        # Correct alpha_prime
        # alpha_prime = alpha_prime - alpha_prime[:, 0:1]
        # print(f"alpha_prime: {alpha_prime}")
        # input("Press Enter to continue...")

        # Check if alpha_prime is valid
        if not check_valid_alpha(alpha_prime):
            print("Invalid alpha_prime")
            continue

        print(f"For n_: {n_}, r_prime: {r_prime}")
        print(f"alpha: {alpha}")
        print(f"v: {v}")
        print(f"b: {b}")
        print(f"alpha_prime: {alpha_prime}")

        input("Press Enter to continue...")
        count += 1


print(f"Dataset size: {len(dataset)}")

# Explore the dataset
import matplotlib.pyplot as plt

n_samples = len(dataset)
n_pos_samples = sum([x[2] for x in dataset])
n_neg_samples = n_samples - n_pos_samples
print(f"Number of samples: {n_samples}")
print(f"Number of positive samples: {n_pos_samples}")
print(f"Number of negative samples: {n_neg_samples}")

n_samples_per_n_r = {}
for d in metadata:
    n_r = (d["n"], d["r"])
    if n_r not in n_samples_per_n_r:
        n_samples_per_n_r[n_r] = 0
    n_samples_per_n_r[n_r] += 1

# Plot number of samples per n, r
plt.figure()
plt.bar([str(k) for k in n_samples_per_n_r.keys()], n_samples_per_n_r.values())
plt.xlabel("n, r")
plt.ylabel("Number of samples")
plt.title("Number of samples per n, r")
plt.show()
