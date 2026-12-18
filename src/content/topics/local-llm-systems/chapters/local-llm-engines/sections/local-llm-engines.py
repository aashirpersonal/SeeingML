# Seconds to first token, then output tokens per second
runs = {"A": (0.20, 20), "B": (0.80, 40)}
for length in (8, 25, 200):
    print("Reply length:", length)
    for engine, (first, rate) in runs.items():
        # The first token is already counted in first.
        seconds = first + (length - 1) / rate
        print(engine, round(seconds, 3), "seconds")
