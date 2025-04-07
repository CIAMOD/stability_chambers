
def iterate_dimensions(max_sum: int):
    """
    Iterator for n and r dimensions that sum to max_sum
    """
    for n in range(1, max_sum + 1):
        for r in range(2, max_sum + 1):
            if n + r <= max_sum:
                yield n, r