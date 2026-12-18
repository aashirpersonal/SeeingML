# Teaching example only. The trusted application supplies the decision.
def may_proceed(proposal, approved_details, decision, expired, authorized):
    # A missing or stale decision must stop the action.
    if not authorized or expired or decision != "approved":
        return False

    return approved_details is not None and proposal == approved_details

# Compare immutable order, amount in pence and currency
original = ("order-17", 2300, "GBP")
changed = ("order-17", 3200, "GBP")

assert may_proceed(original, original, "approved", False, True)
assert not may_proceed(changed, original, "approved", False, True)
assert not may_proceed(original, original, "denied", False, True)
assert not may_proceed(original, original, "approved", True, True)
assert not may_proceed(original, original, "approved", False, False)
print("The original amount passed. Changed, denied, expired and unauthorized actions were blocked.")

# Local simulation. Ages are elapsed hours, and prices are integer pence.
def next_step(order, approved_details, decision, expired, authorized):
    plan, age, status, details = order
    if status != "paid":
        return "report " + status
    deadline = {"monthly": 48, "annual": 14 * 24}.get(plan)
    if deadline is None or age < 0 or age == deadline:  # Check the boundary explicitly.
        return "check exact terms"
    if age > deadline:
        return "outside window"
    if not authorized or expired or decision == "denied":
        return "stop"
    if not may_proceed(details, approved_details, decision, expired, authorized):
        return "request approval"
    return "simulate submission"

monthly = ("monthly", 72, "paid", original)
annual = ("annual", 72, "paid", original)
assert next_step(monthly, original, "approved", False, True) == "outside window"
assert next_step(annual, None, "pending", False, True) == "request approval"
assert next_step(annual, original, "approved", False, True) == "simulate submission"
assert next_step(("annual", 72, "paid", changed), original, "approved", False, True) == "request approval"
assert next_step(("annual", 72, "pending", original), original, "approved", False, True) == "report pending"
assert next_step(("annual", 72, "refunded", original), original, "approved", False, True) == "report refunded"
assert next_step(annual, original, "approved", True, True) == "stop"
assert next_step(annual, original, "approved", False, False) == "stop"
print("The order status and policy checks run before the approval check.")
