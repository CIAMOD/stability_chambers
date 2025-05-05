def count_increasing_sequences(intervals):
    n = len(intervals)
    dp = [0] * n
    dp[0] = 1  # There's one way to start with the first interval

    for i in range(1, n):
        for j in range(i):
            if intervals[j][1] < intervals[i][0]:
                dp[i] += dp[j]

    return sum(dp)


# Example usage:
intervals = [(1, 3), (2, 4), (3, 5)]
result = count_increasing_sequences(intervals)
print("Number of strictly increasing sequences:", result)
