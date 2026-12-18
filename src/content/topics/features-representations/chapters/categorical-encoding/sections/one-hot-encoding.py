import numpy as np
import pandas as pd

# Toy order data. Some postcodes repeat across training rows.
X_train = pd.DataFrame({
    "borough": ["Camden", "Islington", "Hackney"] * 8,
    "cup_size": ["Small", "Medium", "Large", "X-Large"] * 6,
    "postcode": ["NW1", "N1", "E8", "NW5", "N7", "E9"] * 4,
})
y_train = [2.1, 2.6, 3.0, 3.7, 2.4, 2.5, 3.2, 3.5] * 3  # prices in pounds

X_train.loc[0, "borough"] = np.nan

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

borough = make_pipeline(
    SimpleImputer(strategy="constant", fill_value="Missing"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)
preprocess = ColumnTransformer([
    ("borough", borough, ["borough"]),
    ("size", OrdinalEncoder(categories=[["Small", "Medium", "Large", "X-Large"]]), ["cup_size"]),
    ("postcode", TargetEncoder(target_type="continuous", cv=5, random_state=42), ["postcode"]),
], remainder="passthrough")

pipe = make_pipeline(preprocess, Ridge(alpha=1.0))
pipe.fit(X_train, y_train)
orders = pd.DataFrame({
    "borough": ["Camden", "Camden", np.nan],
    "cup_size": ["Medium"] * 3,
    "postcode": ["NW1", "NW2", "NW2"],
})
print("Training mean:", np.mean(y_train))
print("Feature order:", pipe[0].get_feature_names_out())
print(pipe[0].transform(orders).round(3))
print("Estimated prices (£):", pipe.predict(orders).round(2))
