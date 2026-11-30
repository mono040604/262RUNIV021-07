import time

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from split_data import X_train, X_test, y_train, y_test


RANDOM_STATE = 42


def make_model(**overrides):
	"""Create a reproducible random forest with shared settings."""
	params = {
		"random_state": RANDOM_STATE,
		"n_jobs": -1,
	}
	params.update(overrides)
	return RandomForestRegressor(**params)


def format_setting(value):
	return str(value)


def run_ablation(title, parameter_name, values, fixed_params,
				 X_subtrain, X_validation, y_subtrain, y_validation):
	print(f"\n{title}")
	headers = [
		"Setting", "Training R²", "Validation R²", "Generalization Gap (Training R² - Validation R²)",
		"Validation RMSE", "Validation MAE", "Training Time (seconds)",
	]
	rows = []

	for value in values:
		params = dict(fixed_params)
		params[parameter_name] = value
		model = make_model(**params)

		start = time.perf_counter()
		model.fit(X_subtrain, y_subtrain)
		elapsed = time.perf_counter() - start

		train_prediction = model.predict(X_subtrain)
		validation_prediction = model.predict(X_validation)
		train_r2 = r2_score(y_subtrain, train_prediction)
		validation_r2 = r2_score(y_validation, validation_prediction)
		validation_rmse = np.sqrt(mean_squared_error(y_validation, validation_prediction))
		validation_mae = mean_absolute_error(y_validation, validation_prediction)
		rows.append({
			"setting": format_setting(value),
			"validation_r2": validation_r2,
			"values": [
				format_setting(value), f"{train_r2:.6f}", f"{validation_r2:.6f}",
				f"{train_r2 - validation_r2:.6f}", f"{validation_rmse:.6f}",
				f"{validation_mae:.6f}", f"{elapsed:.3f}",
			],
		})

	widths = [max(len(headers[i]), *(len(row["values"][i]) for row in rows))
			  for i in range(len(headers))]
	print(" | ".join(header.ljust(widths[i]) for i, header in enumerate(headers)))
	print("-+-".join("-" * width for width in widths))
	for row in rows:
		print(" | ".join(value.ljust(widths[i])
						 for i, value in enumerate(row["values"])))

	scores = [row["validation_r2"] for row in rows]
	return min(scores), max(scores)


def main():
	# The test set is deliberately not accessed until the final evaluation.
	X_subtrain, X_validation, y_subtrain, y_validation = train_test_split(
		X_train,
		y_train,
		test_size=0.2,
		random_state=RANDOM_STATE,
	)

	experiments = [
		("1) max_depth Ablation", "max_depth",
		 [4, 6, 8, 10, 12, 15, 20, None], {"n_estimators": 100}),
		("2) n_estimators Ablation", "n_estimators",
		 [10, 25, 50, 100, 200, 300], {"max_depth": None}),
	]

	summary = []
	for title, parameter_name, values, fixed_params in experiments:
		minimum, maximum = run_ablation(
			title,
			parameter_name,
			values,
			fixed_params,
			X_subtrain,
			X_validation,
			y_subtrain,
			y_validation,
		)
		summary.append((parameter_name, minimum, maximum, maximum - minimum))

	print("\nValidation R² Summary")
	summary_headers = ["Hyperparameter", "Minimum", "Maximum", "Impact (Maximum - Minimum)"]
	summary_rows = [
		[name, f"{minimum:.6f}", f"{maximum:.6f}", f"{spread:.6f}"]
		for name, minimum, maximum, spread in summary
	]
	summary_widths = [
		max(len(summary_headers[i]), *(len(row[i]) for row in summary_rows))
		for i in range(len(summary_headers))
	]
	print(" | ".join(header.ljust(summary_widths[i])
					 for i, header in enumerate(summary_headers)))
	print("-+-".join("-" * width for width in summary_widths))
	for row in summary_rows:
		print(" | ".join(value.ljust(summary_widths[i])
						 for i, value in enumerate(row)))

	# Final confirmation: fit on the complete training set and evaluate test once.
	final_model = make_model(n_estimators=200, max_depth=None)
	final_model.fit(X_train, y_train)
	test_prediction = final_model.predict(X_test)
	test_r2 = r2_score(y_test, test_prediction)
	test_rmse = np.sqrt(mean_squared_error(y_test, test_prediction))
	test_mae = mean_absolute_error(y_test, test_prediction)

	print("\nFinal Test Set Evaluation (The test set was not used for tuning and is evaluated once here)")
	print(f"R²: {test_r2:.6f}")
	print(f"RMSE: {test_rmse:.6f}")
	print(f"MAE: {test_mae:.6f}")


if __name__ == "__main__":
	main()
