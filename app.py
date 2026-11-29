import joblib
import pandas as pd


loaded = joblib.load("model/dimond_model.joblib")
model = loaded["model"]
category_mappings = loaded["category_mappings"]

columns = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]


def read_value(prompt):
	value = input(prompt).strip()
	if value.lower() == "q":
		return None
	return value


while True:
	try:
		values = {}
		numeric_columns = ("carat", "depth", "table", "x", "y", "z")

		for column in columns:
			value = read_value(f"{column} (or q to quit): ")
			if value is None:
				raise KeyboardInterrupt
			if column in numeric_columns:
				values[column] = float(value)
			else:
				values[column] = category_mappings[column][value]

		features = pd.DataFrame([[values[column] for column in columns]], columns=columns)
		price = model.predict(features)[0]
		print(f"Predicted price: ${price:.2f}")
	except KeyboardInterrupt:
		break
	except (ValueError, KeyError, TypeError) as error:
		print(f"Invalid input ({error}). Please enter all values again, or q to quit.")