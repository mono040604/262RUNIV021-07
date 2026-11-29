from sklearn.model_selection import train_test_split
import pandas as pd

# Read the data
data = pd.read_csv("data/diamonds.csv")

# Print the data shape and the first 5 rows
print("Data shape:", data.shape)
print(data.head())

# Use the price column as the target and the remaining columns as features
X = data.drop(columns="price")
y = data["price"]

# Split the data into training and testing sets at an 8:2 ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Map the ordered categorical columns to numeric values
category_mappings = {
    "cut": {"Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4},
    "color": {"J": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D": 6},
    "clarity": {
        "I1": 0,
        "SI2": 1,
        "SI1": 2,
        "VS2": 3,
        "VS1": 4,
        "VVS2": 5,
        "VVS1": 6,
        "IF": 7,
    },
}

for column, mapping in category_mappings.items():
    X_train[column] = X_train[column].map(mapping)
    X_test[column] = X_test[column].map(mapping)

# Print the first 3 training rows and missing-value counts
print("First 3 rows of X_train:")
print(X_train.head(3))
print("Missing values in X_train:")
print(X_train.isna().sum())

# Print the sizes of the training and testing sets
print("Training set size:", X_train.shape)
print("Testing set size:", X_test.shape)