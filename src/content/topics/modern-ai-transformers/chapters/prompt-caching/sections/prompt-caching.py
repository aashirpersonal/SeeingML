# Hypothetical dollars per million input tokens.
ordinary, write, read = 3.00, 3.75, 0.30
prefix, question = 10000, 200
# Every request has an identical prefix. An expired entry needs a fresh write.
for requests, writes in [(1, 1), (5, 1), (5, 5)]:
    hits = requests - writes
    baseline = requests * (prefix + question) * ordinary
    cached = prefix * (writes * write + hits * read) + requests * question * ordinary
    print(f"{requests} calls, {hits} hits: "
          f"regular USD {baseline/1e6:.4f}, cached USD {cached/1e6:.4f}")
# Output tokens cost the same in both scenarios, so we omit them.
