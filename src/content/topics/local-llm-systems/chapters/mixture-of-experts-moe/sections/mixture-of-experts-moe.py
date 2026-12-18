for bits in (16, 8, 4):
    gib = 20e9 * bits / 8 / 2**30
    print(bits, round(gib, 2))  # 37.25, 18.63, 9.31 GiB
