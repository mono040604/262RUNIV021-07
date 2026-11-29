from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from split_data import category_mappings


data = pd.read_csv("data/diamonds.csv")
data = data.loc[(data[["x", "y", "z"]] != 0).all(axis=1)].copy()

feature_columns = ["carat", "cut", "color", "clarity"]
target_columns = ["depth", "table", "x", "y", "z"]

X = data[feature_columns].copy()
for column in ("cut", "color", "clarity"):
	X[column] = X[column].map(category_mappings[column])
y = data[target_columns]

X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
	n_estimators=100, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
for index, target in enumerate(target_columns):
	score = r2_score(y_test[target], predictions[:, index])
	print(f"{target} R²: {score:.4f}")

model_path = Path("model/geometry_model.joblib")
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_path)
