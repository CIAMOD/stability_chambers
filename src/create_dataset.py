import numpy as np
from src.utils import generate_random_alpha_matrices, calculate_M_vector


def iterate_dimensions(max_sum: int):
    """
    Iterator for n and r dimensions that sum to max_sum
    """
    for n in range(1, max_sum + 1):
        for r in range(2, max_sum + 1):
            if n + r <= max_sum:
                yield n, r


MAX_SUM = 8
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
    if r in LIMITS and n <= LIMITS[r]:
        alpha_matrices = generate_random_alpha_matrices(1000, n, r)
        M = calculate_M_vector(alpha_matrices, 0)

        # Find N_SAMPLES_PER_CLASS alphas with same M vector and N_SAMPLES_PER_CLASS alphas with different M vector
        buckets = {}  # hash of M vector --> list of indices of alpha_matrices
        for M_idx, M_val in enumerate(M):
            hash_key = tuple(M_val)
            if hash_key not in buckets:
                buckets[hash_key] = []
            buckets[hash_key].append(M_idx)

        # Pick random pairs of possitive samples (same bucket)
        n_pos_samples = 0
        for M_hash, bucket in buckets.items():
            if len(bucket) < 2:
                continue
            for i in range(0, len(bucket), 2):
                dataset.append((alpha_matrices[i], alpha_matrices[i + 1], 1))
                metadata.append(
                    {
                        "alpha1": alpha_matrices[i],
                        "alpha2": alpha_matrices[i + 1],
                        "label": 1,
                        "n": n,
                        "r": r,
                        "M_1": M_hash,
                        "M_2": M_hash,
                    }
                )
                n_pos_samples += 1

        if len(buckets) < 2:
            print("Not enough unique M vectors!!!!!!!!!!!!!!!!")
            continue

        count = 0
        while count < n_pos_samples:
            b_idx1, b_idx2 = np.random.choice(len(buckets), 2, replace=False)
            idx1 = np.random.choice(buckets[list(buckets.keys())[b_idx1]])
            idx2 = np.random.choice(buckets[list(buckets.keys())[b_idx2]])
            dataset.append((alpha_matrices[idx1], alpha_matrices[idx2], 0))
            metadata.append(
                {
                    "alpha1": alpha_matrices[idx1],
                    "alpha2": alpha_matrices[idx2],
                    "label": 0,
                    "n": n,
                    "r": r,
                    "M_1": list(buckets.keys())[b_idx1],
                    "M_2": list(buckets.keys())[b_idx2],
                }
            )
            count += 1

print(f"Dataset size: {len(dataset)}")

# Save the dataset
import pickle

with open("data/dataset_dummy.pkl", "wb") as f:
    pickle.dump(dataset, f)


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
