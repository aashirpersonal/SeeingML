import pandas as pd

df = pd.DataFrame({
    "rent_gbp": [1650, 2150, 1480, 2680, 1920, 9500],
    "rooms": [1, 2, 1, 3, 2, 4],
    "borough": ["Hackney", "Camden", "Greenwich", "Richmond", "Hackney", "Mayfair"],
})

# Compare Mean vs Median and SD vs IQR immediately
q1, med, q3 = df["rent_gbp"].quantile([0.25, 0.5, 0.75])
print(f"Mean: £{df['rent_gbp'].mean():.0f} | Median: £{med:.0f}")
print(f"SD:   £{df['rent_gbp'].std():.0f} | IQR:    £{q3 - q1:.0f}")
centred = df["rent_gbp"] - df["rent_gbp"].mean()
skew = (centred**3).mean() / (centred**2).mean()**1.5
print(f"Unadjusted skew: {skew:.2f}")
print("Mean rooms:", round(df["rooms"].mean(), 2))
print("Most frequent boroughs:", df["borough"].mode().tolist())
