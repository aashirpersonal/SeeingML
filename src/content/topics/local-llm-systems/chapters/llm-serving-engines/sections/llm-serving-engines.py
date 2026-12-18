from math import ceil
def pages(lengths, block=16):
    return sum(ceil(n / block) for n in lengths)

print(pages([1, 16, 17]))  # 4
# Example pool after weights and workspace, 256 KiB per token.
pool = 35 * 2**30
page_bytes = 16 * 256 * 1024
print(pool // page_bytes // pages([32768]))  # 4 full requests
