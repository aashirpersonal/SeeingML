baseline_ms = 30
round_ms = 50
for emitted in (1, 2, 4):
    print(emitted, round_ms / emitted, "ms per output token")
