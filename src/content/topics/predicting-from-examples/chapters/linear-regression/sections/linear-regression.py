import numpy as np

sizes  = np.array([34, 46, 54, 66, 76, 86, 98, 110, 122, 134])
prices = np.array([265, 310, 375, 390, 460, 455, 530, 540, 615, 645])

# Fit linear regression (slope m, intercept b)
m, b = np.polyfit(sizes, prices, deg=1)
preds = b + m * sizes

# Compute R² directly from squared mistakes
ss_res = np.sum((prices - preds) ** 2)
ss_tot = np.sum((prices - prices.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"Rule: £{b:.0f}k + £{m:.1f}k per m²  (R² = {r2:.2f})")
print(f"Predicted price for a 75 m² flat: £{b + m * 75:.0f}k")

m2, b2 = np.polyfit(np.append(sizes, 44), np.append(prices, 910), deg=1)
print(f"After adding the studio: £{b2 + m2 * 75:.0f}k")

# Return to the original ten sales. A studio has no separate bedroom.
bedrooms = np.array([0, 1, 2, 2, 3, 2, 3, 3, 4, 4])
X = np.column_stack([np.ones(len(sizes)), sizes, bedrooms])
weights = np.linalg.lstsq(X, prices, rcond=None)[0]
for count in (2, 3):
    estimate = np.array([1, 75, count]) @ weights
    print(f"75 m², {count} bedrooms: £{estimate:.0f}k")
