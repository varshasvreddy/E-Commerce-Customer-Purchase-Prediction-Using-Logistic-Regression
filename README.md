# E-Commerce Customer Purchase Prediction

An educational, end-to-end binary classification project based on the Sapphire IQ brief. It predicts the `Purchase` label (`1` = purchase, `0` = no purchase) from the supplied 10,000-row e-commerce dataset.

## Run it

Requires Python 3.9 or newer, pandas, and NumPy.

```powershell
python -m pip install -r requirements.txt
python predict_purchase.py
```

The script prints a dataset overview, missing-value counts, purchase balance, holdout metrics, confusion matrix, five example predictions for held-out customers, and the largest positive and negative model weights. It uses a fixed random seed so the split and reported results are reproducible.

## Project workflow

1. Load and inspect the data; check the label and duplicate rows.
2. Remove `Customer_ID` from the predictors because it is an identifier, not customer behavior.
3. Split into stratified training and test sets (80/20).
4. Fit preprocessing rules on training data only: cap numeric outliers with training IQR fences, impute numeric missing values with training medians, impute categories with training modes, one-hot encode categories, and standardize numeric columns.
5. Fit logistic regression with batch gradient descent and L2 regularization.
6. Evaluate only on the held-out test set using accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix.

## Important interpretation notes

- The 0.5 probability threshold is a starting point. Choose a threshold based on campaign capacity and the relative costs of missing a buyer versus contacting someone who will not buy.
- `Cart_Items` and `Cart_Value_INR` may only be available after a customer has started building a cart. Decide when the prediction will be made before using those columns; remove any feature that is unavailable at that point.
- Model weights describe associations in this dataset. They do not show that changing a feature will cause purchases to rise.
- This is a learning project. The random holdout does not establish future performance; a real deployment should use time-based validation, monitor drift, and review privacy and fairness implications.

## Files

- `data/ecommerce_purchase_prediction.csv` - supplied dataset copy
- `predict_purchase.py` - complete training and evaluation workflow
- `results.md` - run summary and interpretation
