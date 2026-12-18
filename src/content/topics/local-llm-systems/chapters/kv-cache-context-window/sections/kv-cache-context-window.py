per_token = 2 * 64 * 8 * 128 * 2
tokens = 32768
print(per_token * tokens / 2**30)  # 8.0 GiB
print((23 - 19.9 - 0.5) * 2**30 // per_token)  # last whole token
