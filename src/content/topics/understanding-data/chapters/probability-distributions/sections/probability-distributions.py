import numpy as np
from scipy import stats

# 1. Probability of missing the deadline, with mean=32, sd=6
cutoff = 40
late_prob = stats.norm.sf(cutoff, loc=32, scale=6)
print(f"Chance of taking > {cutoff} min: {late_prob:.1%}")

# 2. Compare simulated and predicted spread across batches of die rolls
rng = np.random.default_rng(42)
die_sd = np.arange(1, 7).std()
for n in (1, 3, 10, 30):
    means = rng.integers(1, 7, size=(10000, n)).mean(axis=1)
    print("Rolls:", n, "| simulated SD", round(means.std(), 3),
          "| expected", round(die_sd / np.sqrt(n), 3))

# 3. Safe log transform for skewed positive/zero money features
orders = np.array([12, 18, 24, 35, 60, 140, 460, 1100])
orders_log = np.log1p(orders)
print("Raw skew:", round(stats.skew(orders), 2), "| Log skew:", round(stats.skew(orders_log), 2))
