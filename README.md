# Model Interpretability: LIME and SHAP on Random Forests

Two notebooks that open up a "black box" model and explain individual predictions, one with **LIME** and one with **SHAP**.

## Problem

Random forests and other non-linear models often predict well, but they don't say *why* they made a given prediction. That makes them hard to trust, debug or defend. These notebooks show how two model-agnostic tools turn a single prediction into a list of feature contributions.

## Approach

| Notebook | Task | Data | Model | Explainer |
|---|---|---|---|---|
| [`LIME.ipynb`](LIME.ipynb) | Classify mushrooms as edible or poisonous | UCI Mushroom data, 8,124 rows, 22 categorical features | Random forest, 500 trees, on one-hot features | `lime.lime_tabular.LimeTabularExplainer` |
| [`SHAP.ipynb`](SHAP.ipynb) | Predict median house value | Boston Housing data, 506 rows, 13 features | Random forest regressor, 200 trees | `shap.TreeExplainer` |

Both use an 80/20 train/test split with `random_state=42`. The datasets are read at run time from public CSV files, so nothing is stored in this repo.

## Results

All numbers below are the saved outputs in the notebooks.

**LIME (mushrooms)**

- The random forest scores 1.0 out-of-bag and 100% accuracy on both train and test sets. The Mushroom data is close to perfectly separable, so the point of this notebook is the explanation, not the score.
- For one poisonous test example, LIME's local model gives `odor=foul` the largest push toward "poisonous" (+0.27), followed by `gill-size=broad` (-0.13).
- A what-if check changes only the odor: the forest's P(poisonous) drops from 1.0 to 0.58 on average across the other odors. The real effect of `odor=foul` (0.42) is larger than LIME's linear estimate (0.27), which the notebook discusses.

**SHAP (house prices)**

- The forest reaches R² 0.977 on train and 0.880 on test (out-of-bag R² 0.838).
- SHAP ranks `rm` (average rooms) and `lstat` (share of lower-status population) far above every other feature, which matches the forest's own impurity importances (48.7% and 32.6%).
- The notebook also has force plots for single and stacked predictions, a dependence plot for every feature and a mean-importance bar chart.

![SHAP summary plot](images/shap_summary.png)

*SHAP summary plot from `SHAP.ipynb`: each dot is one training house, red is a high feature value, and the x-axis is that feature's effect on the predicted price.*

## How to run

The notebooks were written in 2019 on Python 3.7, and `requirements.txt` pins libraries from that time. `LIME.ipynb` uses `OneHotEncoder(categorical_features=...)`, which scikit-learn removed in 0.22, so a current scikit-learn will not run it unchanged.

```bash
git clone https://github.com/Shubh-kr/Model_Interpretability.git
cd Model_Interpretability
python3.7 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

An internet connection is needed the first time, because both notebooks download their CSV.

## Notes

- The Boston Housing data includes a `B` (`black`) column built from the racial makeup of each town, and scikit-learn removed the dataset in version 1.2 for that reason. It is kept here only because the notebook was written around it. A newer version would use the California Housing data instead.
- Interactive outputs (LIME's HTML table, SHAP's force plots) don't render on GitHub. Open the notebooks in Jupyter or [nbviewer](https://nbviewer.org/github/Shubh-kr/Model_Interpretability/tree/master/) to see them.
