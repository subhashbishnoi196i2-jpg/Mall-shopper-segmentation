# Mall shopper segmentation

How can two groups with similar incomes have spending scores of 82 and 17? This project explores 200 mall customers and compares K-Means, hierarchical clustering and DBSCAN to plan five retail offers.

![K-Means shopper groups with centres marked by stars](screenshots/03.png)

## Run the notebook

Use Python 3.12. Extract the ZIP, open a terminal inside the project folder and run these commands.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open **MallShopperSegmentation_UnsupervisedLearning.ipynb** and choose **Run → Run All Cells**. Keep the CSV in the same folder. Running the last section recreates both model files. The notebook also contains the saved outputs for reading without running Python.

## Dataset

[Mall Customer Segmentation Data on Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) · The supplied CSV is included as Mall_Customers.csv. Income is measured in thousands of US dollars. A spending score is a 1–100 rating. CustomerID is excluded because it is an identifier.

## Results

| Method | Groups | Silhouette | Customers grouped |
|---|---:|---:|---:|
| K-Means | 5 | 0.555 | 200 |
| Ward hierarchical | 5 | 0.554 | 200 |
| DBSCAN | 4 | 0.597 | 149 |

DBSCAN scores exclude 51 noise points. K-Means covers the full sample and assigns new shoppers to an existing group. Its two inputs give a clearer split than adding age and gender (silhouette 0.314 for the expanded model).

| Persona | Customers | Mean income (k$) | Mean score | Offer to test |
|---|---:|---:|---:|---|
| Everyday shoppers | 81 | 55.3 | 49.5 | Café voucher with clothing purchase |
| Premium shoppers | 39 | 86.5 | 82.1 | Collection preview |
| Careful spenders | 35 | 88.2 | 17.1 | Product demonstration |
| Budget shoppers | 23 | 26.3 | 20.9 | Entrance coupon |
| Young enthusiasts | 22 | 25.7 | 79.4 | Fashion and snack bundle |

## Try a prediction

After running the notebook, put this in a new cell.

```python
classify_shopper(Age=22, AnnualIncome=30, SpendingScore=85, Gender="Female")
```

The saved model returns **Young enthusiasts**. Here 30 means annual income of 30,000 US dollars. Age and gender are accepted for context. Only income and score determine the prediction.

## Explore the outputs

- [Ten notebook output captures](Notebook_Screenshots.pdf) include the elbow curve, dendrogram, DBSCAN tuning grid and predictions.
- [Summary report](summary_report.md) explains the campaign proposal and its limitations.
- The screenshots folder contains individual PNGs. The two joblib files store the fitted scaler and K-Means model with persona names.
