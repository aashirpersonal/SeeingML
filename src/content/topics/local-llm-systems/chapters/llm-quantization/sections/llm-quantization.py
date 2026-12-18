for bpw in (16, 4.85, 4):
    size = 70.6e9 * bpw / 8
    print(bpw, round(size / 1e9, 1), "GB", round(size / 2**30, 1), "GiB")
