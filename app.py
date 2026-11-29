import joblib
import pandas as pd


loaded = joblib.load("model/diamond_model.joblib")
model = loaded["model"]
category_mappings = loaded["category_mappings"]
geometry_model = joblib.load("model/geometry_model.joblib")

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

		carats = [round(0.20 + index * 0.05, 2) for index in range(57)]
		candidate_columns = ["carat", "cut", "color", "clarity"]
		candidates = pd.DataFrame(
			[
				[carat, 
				 category_mappings["cut"][cut],
				 category_mappings["color"][color],
				 category_mappings["clarity"][clarity]]
				for carat in carats
				for cut in category_mappings["cut"]
				for color in category_mappings["color"]
				for clarity in category_mappings["clarity"]
			],
			columns=candidate_columns,
		)

		geometry = geometry_model.predict(candidates)
		complete_candidates = pd.DataFrame(
			[
				list(candidate) + list(dimensions)
				for candidate, dimensions in zip(candidates.to_numpy(), geometry)
			],
			columns=columns,
		)
		complete_candidates["predicted_price"] = model.predict(complete_candidates)
		affordable = complete_candidates[
			complete_candidates["predicted_price"] <= budget
		]
		if affordable.empty:
			print("No diamonds found within this budget.")
			return

		recommendations = affordable.sort_values("predicted_price", ascending=False).head(5)
		cut_labels = {value: key for key, value in category_mappings["cut"].items()}
		color_labels = {value: key for key, value in category_mappings["color"].items()}
		clarity_labels = {
			value: key for key, value in category_mappings["clarity"].items()
		}
		for _, diamond in recommendations.iterrows():
			print(
				f"carat: {diamond['carat']}, cut: {cut_labels[diamond['cut']]}, "
				f"color: {color_labels[diamond['color']]}, "
				f"clarity: {clarity_labels[diamond['clarity']]}, "
				f"predicted price: ${diamond['predicted_price']:.2f}"
			)
		print(f"The maximum carat weight available within the budget: {affordable['carat'].max()}")
	except (ValueError, KeyError, TypeError, OSError) as error:
		print(f"Unable to recommend diamonds: {error}")


def evaluate_price():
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

		asking_input = read_value("Asking price in USD (or q to return to menu): ")
		if asking_input is None:
			return
		asking_price = float(asking_input)
		if asking_price < 0:
			print("Asking price must be non-negative.")
			return

		features = pd.DataFrame([[values[column] for column in columns]], columns=columns)
		predicted_price = model.predict(features)[0]
		if predicted_price == 0:
			print("Unable to evaluate: predicted price is zero.")
			return

		difference = asking_price - predicted_price
		percentage = difference / predicted_price * 100
		if percentage > 10:
			result = "Overpriced"
		elif percentage < -10:
			result = "Good deal"
		else:
			result = "Fair price"

		print(f"Predicted fair price: ${predicted_price:.2f}")
		print(f"Seller's asking price: ${asking_price:.2f}")
		print(f"Difference: ${difference:.2f}")
		print(f"Percentage difference: {percentage:.2f}%")
		print(f"Evaluation: {result}")
	except (ValueError, KeyError, TypeError) as error:
		print(f"Invalid input ({error}). Please enter all values again.")


while True:
	print("\n1. Predict the price of a single diamond")
	print("2. Recommend diamonds within a budget")
	print("3. Evaluate a seller's asking price")
	print("q. Exit")
	choice = input("Please select a function: ").strip().lower()
	if choice == "1":
		predict_price()
	elif choice == "2":
		recommend_by_budget()
	elif choice == "3":
		evaluate_price()
	elif choice == "q":
		break
	else:
		print("Invalid option. Please try again.")
		