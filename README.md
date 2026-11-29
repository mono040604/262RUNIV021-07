# Diamond Price Prediction Model and CLI Service

Data Science and Artificial Intelligence (General Education) course assignment.

- Repository: https://github.com/mono040604/262RUNIV021-07
- Author: mono040604
- Topic: Predicting diamond prices from physical attributes (a regression task)
- Features: price prediction, budget-based diamond recommendation, and seller asking-price evaluation

## 1. Overview

This project applies machine learning to a public dataset to build a regression model that predicts diamond prices, and provides a command-line interface (CLI) that turns the model into a usable service. The workflow covers the full process: data collection, preprocessing, model training and comparison, evaluation, saving the model with joblib, and loading it in a separate application.

## 2. Dataset

- Source: seaborn diamonds dataset (https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv)
- Size: 53,940 rows, 10 columns, no missing values
- Features (9): carat, cut, color, clarity, depth, table, x, y, z
- Target (1): price (USD, continuous values from $326 to $18,823)
- cut, color, clarity are ordinal categorical variables, encoded as numeric ranks (higher is better):
  - cut: Fair=0, Good=1, Very Good=2, Premium=3, Ideal=4
  - color: J=0, I=1, H=2, G=3, F=4, E=5, D=6
  - clarity: I1=0, SI2=1, SI1=2, VS2=3, VS1=4, VVS2=5, VVS1=6, IF=7

The dataset is stored locally at `data/diamonds.csv`.

## 3. Requirements

- Python 3.13 (or a compatible version)
- Packages listed in `requirements.txt` (pandas, scikit-learn, joblib, etc.)

## 4. Setup

```bash
# Create and activate a virtual environment (Windows)
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 5. Reproducing the models

The trained model files (`*.joblib`) are NOT included in this repository, because GitHub rejects single files larger than 100 MB. Generate them locally before running the application:

```bash
python split_data.py      # load data, split into train/test, encode categorical features
python train.py           # train and compare three regression models
python save_model.py      # save the best price model to model/diamond_model.joblib
python train_geometry.py  # train the geometry model and save to model/geometry_model.joblib
```

After these steps, `model/diamond_model.joblib` and `model/geometry_model.joblib` will exist and the CLI application can run.

## 6. Project structure

- `split_data.py` - data loading, 8:2 train/test split, ordinal encoding of cut/color/clarity
- `train.py` - trains LinearRegression, DecisionTreeRegressor and RandomForestRegressor; compares R2, RMSE and MAE; selects the best model
- `save_model.py` - rebuilds the best model via a class-name registry, fits it, and saves both the model and the category mappings with joblib
- `train_geometry.py` - trains a multi-output RandomForest that predicts depth/table/x/y/z from carat and the 4C grades, then saves it with joblib. Used by Feature 2 to complete candidate configurations.
- `app.py` - CLI application that loads both saved models and provides the three features
- `data/diamonds.csv` - the dataset
- `requirements.txt` - pinned dependencies
- `.gitignore` - excludes `.venv`, `__pycache__` and `*.joblib`

## 7. Model performance

Three models were trained and compared on the test set (10,788 rows):

| Model | R2 | RMSE | MAE |
|---|---|---|---|
| LinearRegression | 0.9057 | 1224.60 | 805.27 |
| DecisionTreeRegressor | 0.9664 | 730.99 | 351.22 |
| RandomForestRegressor | 0.9816 | 540.93 | 266.57 |

RandomForestRegressor was selected as the final model. Its R2 of 0.9816 means it explains 98.16% of the variance in diamond prices, exceeding the 80% requirement.

A second model (geometry model) was trained for Feature 2. It predicts the five physical dimensions from `carat`, `cut`, `color` and `clarity` as a multi-output regression task. Test-set R2 per target:

| Target | R2 |
|---|---|
| depth | 0.0483 |
| table | 0.2660 |
| x | 0.9956 |
| y | 0.9175 |
| z | 0.8555 |

The physical dimensions x/y/z are strongly determined by carat weight and are predicted accurately. Depth and table are cut-design choices with little dependence on the inputs, so their lower R2 is expected; they do not affect the recommendation logic.

## 8. CLI features

Run the application:

```bash
python app.py
```

Feature 1 - Predict the price of a single diamond:
Enter the 9 attributes (carat, cut, color, clarity, depth, table, x, y, z). Numeric attributes are entered as numbers; cut/color/clarity are entered as text (e.g. Ideal, D, VS1). Type "q" at any prompt to quit. Example: 0.23 / Ideal / E / SI2 / 61.5 / 55 / 3.95 / 3.98 / 2.43 -> $385.38

Feature 2 - Recommend diamonds within a given budget:
Enter a budget in USD. The program enumerates candidate configurations (carat from 0.20 to 3.00 in 0.05 steps, crossed with all cut/color/clarity grades). For each candidate, the geometry model completes depth/table/x/y/z, and the price model estimates the price. Candidates priced at or below the budget are sorted by carat in descending order, and the top 5 are printed with the maximum affordable carat weight. Example: budget 1000 -> 5 configurations, maximum carat 0.60.

Feature 3 - Evaluate a seller's asking price:
Enter the 9 attributes plus the seller's asking price. The price model computes the fair price and compares it with the asking price. If the asking price is more than 10% above the estimate it reports "Overpriced", more than 10% below it reports "Good deal", otherwise "Fair price". Example: the diamond from Feature 1 with an asking price of $500 -> "Overpriced" (fair price $385.38).

The main menu lets the user run any feature repeatedly; type "q" to exit. Each feature is committed separately to this repository.

## 9. Attribution

- Dataset: seaborn-data repository (mwaskom/seaborn-data on GitHub), used as the public data source for this assignment.
- Course example code referenced: https://github.com/cgsong0730/ds_and_ai
