import os
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from split_data import X_train, y_train, category_mappings
from train import best_model

model_classes = {
    "LinearRegression": LinearRegression,
    "DecisionTreeRegressor": DecisionTreeRegressor,
    "RandomForestRegressor": RandomForestRegressor,
}

model_params = {
    "LinearRegression":{},
    "DecisionTreeRegressor":{"random_state": 42},
    "RandomForestRegressor":{"n_estimators": 100, "random_state": 42, "n_jobs": -1},
}

model = model_classes[best_model](**model_params[best_model])

model.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)
joblib.dump(
    {"model": model, "category_mappings": category_mappings},
    "model/diamond_model.joblib",
)
print(f"best model {best_model} is saved")