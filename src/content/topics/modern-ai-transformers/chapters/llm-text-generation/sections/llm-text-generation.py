import torch


def distribution(logits, temperature, *, top_k=None, top_p=1.0):
    """One row of scores. Compare one truncation rule at a time."""
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Require temperature >= 0 and 0 < top_p <= 1")
    if top_k is not None and (top_p != 1 or not 1 <= top_k <= len(logits)):
        raise ValueError("Choose one filter and a valid k")
    if temperature == 0:
        result = torch.zeros_like(logits)
        result[logits.argmax()] = 1
        return result

    probs = torch.softmax(logits / temperature, dim=0)
    if top_k is None and top_p == 1:
        return probs
    ranked, order = probs.sort(descending=True, stable=True)
    if top_k is not None:
        ranked[top_k:] = 0
    else:
        # Keep the token that reaches p and remove all subsequent tokens.
        previous_mass = ranked.cumsum(0)[:-1]
        ranked[1:] = ranked[1:].masked_fill(previous_mass >= top_p, 0)
    return torch.zeros_like(probs).scatter(0, order, ranked / ranked.sum())


torch.manual_seed(42)
logits = torch.tensor([2.0, 1.6, 0.7, -0.1])


def show(t, **filters):
    probs = distribution(logits, t, **filters)
    draws = torch.multinomial(probs, 1000, replacement=True)
    print(t, filters, [round(p, 4) for p in probs.tolist()],
          torch.bincount(draws, minlength=len(logits)).tolist())


for t in [0.0, 0.5, 1.0, 2.0]:
    show(t)

for t in [0.5, 2.0]:
    show(t, top_p=0.90)
    show(t, top_k=2)
