# Mercedes-Benz Greener Manufacturing

A notebook experiment for predicting the target `y` from the Mercedes-Benz
Greener Manufacturing training data. It removes zero-variance features,
applies preprocessing and PCA, trains an XGBoost regressor, and writes a
submission CSV.

## Data

Download the competition data from
[Kaggle](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/data).
Place `train.csv` and `test.csv` in the working directory. They are not
included in this repository.

## Run

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Run `Merc_benz_project.ipynb` from top to bottom. The final prediction step
writes `submission.csv`.

## Limitations

The notebook is an exploratory competition entry, not a production model.
Cross-validation results are data- and split-dependent; validate preprocessing
and evaluation choices before relying on them. The current PCA/model path
selects numeric columns, so categorical inputs are not represented in the
trained model.
