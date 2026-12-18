seconds = 210e-6 + 16384 / (0.11 * 1e9)
for exchanges in (1, 2 * 80):
    print(round(seconds * exchanges * 1000, 2), "ms")
