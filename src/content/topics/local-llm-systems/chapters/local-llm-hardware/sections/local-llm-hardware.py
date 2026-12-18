weights = 8e9 * 4.85 / 8   # assumed average bits per weight
print(weights / 2**30, "GiB")
bandwidth = 272e9          # bytes per second
fraction = 0.78            # example assumption
print(bandwidth * fraction / weights, "tokens/s, weights only")
