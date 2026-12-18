import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

X_train = np.array([[10], [12], [-999], [15], [18], [21]])
y_train = [20, 24, 31, 30, 36, 42]
X_test = np.array([[-999], [25]])

# Convert hidden -999 sentinel codes to real NaN first
X_train = np.where(X_train == -999, np.nan, X_train)
X_test  = np.where(X_test  == -999, np.nan, X_test)

# Fit median imputer on Train ONLY, and auto-append binary missingness flags!
pipe = make_pipeline(
    SimpleImputer(strategy="median", add_indicator=True),
    Ridge(alpha=1.0),
)
pipe.fit(X_train, y_train)
print("Training median:", pipe[0].statistics_)
print("Imputed value and flag:", pipe[0].transform(X_test))
print("Predictions:", pipe.predict(X_test).round(2))

# Flag unusual days for review. Leave the original receipts intact.
sales = np.array([280, 310, 325, 340, 355, 360, 370, 385,
                  395, 410, 425, 440, 465, 490, 760, 2900])
q1, q3 = np.quantile(sales, [0.25, 0.75])
margin = 1.5 * (q3 - q1)
outside = (sales < q1 - margin) | (sales > q3 + margin)
print("Check receipts:", sales[outside])
