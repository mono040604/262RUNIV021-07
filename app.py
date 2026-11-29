import joblib
import pandas as pd


loaded = joblib.load("model/diamond_model.joblib")
model = loaded["model"]
category_mappings = loaded["category_mappings"]

columns = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]


def read_value(prompt):
	value = input(prompt).strip()
	if value.lower() == "q":
		return None
	return value


def predict_price():
	numeric_columns = ("carat", "depth", "table", "x", "y", "z")
	try:
		values = {}
		for column in columns:
			value = read_value(f"{column} (or q to return to menu): ")
			if value is None:
				return
			if column in numeric_columns:
				values[column] = float(value)
			else:
				values[column] = category_mappings[column][value]

		features = pd.DataFrame([[values[column] for column in columns]], columns=columns)
		price = model.predict(features)[0]
		print(f"Predicted price: ${price:.2f}")
	except (ValueError, KeyError, TypeError) as error:
		print(f"Invalid input ({error}). Please enter all values again.")


def recommend_by_budget():
	budget_input = read_value("Budget in USD (or q to return to menu): ")
	if budget_input is None:
		return

	try:
		budget = float(budget_input)
		if budget < 0:
			print("Budget must be non-negative.")
			return

		diamonds = pd.read_csv("data/diamonds.csv")
		affordable = diamonds[diamonds["price"] <= budget]
		if affordable.empty:
			print("No diamonds found within this budget.")
			return

		recommendations = affordable.sort_values("carat", ascending=False).head(5)
		for _, diamond in recommendations.iterrows():
			print(
				f"carat: {diamond['carat']}, cut: {diamond['cut']}, "
				f"color: {diamond['color']}, clarity: {diamond['clarity']}, "
				f"price: ${diamond['price']:.2f}"
			)
		print(f"Maximum carat available within this budget: {affordable['carat'].max()}")
	except (ValueError, KeyError, OSError) as error:
		print(f"Unable to recommend diamonds: {error}")


while True:
	print("\n1. Predict the price of a single diamond")
	print("2. Recommend diamonds within a budget")
	print("q. Exit")
	choice = input("Please select a function: ").strip().lower()
	if choice == "1":
		predict_price()
	elif choice == "2":
		recommend_by_budget()
	elif choice == "q":
		break
	else:
		print("Invalid option. Please try again.")
		