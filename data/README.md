# Data

The dataset is **not** committed to Git (150 MB, and Kaggle's licence asks
users to download it themselves).

1. Download `creditcard.csv` from Kaggle:
   <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
   (or with the Kaggle CLI: `kaggle datasets download -d mlg-ulb/creditcardfraud --unzip -p data/`)
2. Place it at `data/creditcard.csv`.

Expected schema: `Time, V1 ... V28, Amount, Class` - 284,807 rows, 492 frauds (0.172 %).

`data/processed/` is created by `python -m src.data_pipeline` and is git-ignored.

For tests without the real file, `python -m src.synthetic` writes a stand-in
CSV with the same schema. It is used only by the unit tests; it is not used
for any result in the report.
