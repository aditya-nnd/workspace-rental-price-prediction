# Workspace Rental Price Tier Prediction

An IIT Madras Machine Learning Practice project that predicts the rental price tier of workspaces using supervised multiclass classification.

## Project overview

The target, `price_tier`, consists of four categories (1–4). The model uses workspace characteristics such as geographical location, seating capacity, review dates, and facilities to predict the appropriate tier. The primary evaluation metric is Macro F1.

## Workflow

1. Exploratory data analysis and duplicate removal.
2. Stratified 80:20 training-validation split.
3. Date feature engineering and custom facility feature extraction.
4. Numerical median imputation, categorical mode imputation, and one-hot encoding.
5. Numerical standardization for Logistic Regression.
6. Comparison of Logistic Regression, XGBoost, and LightGBM.
7. LightGBM hyperparameter tuning with RandomizedSearchCV and three-fold cross-validation.
8. Evaluation using Macro F1, a classification report, a confusion matrix, and gain-based feature importance.
9. Final training on all cleaned labelled data and prediction on the separate Kaggle test dataset.

Data-dependent preprocessing is fitted within the pipeline to reduce preprocessing leakage.

## Dataset

The data was provided through the original Kaggle competition for the IIT Madras Machine Learning Practice project. The labelled dataset originally contains 279,746 observations; 278,586 remain after duplicate removal. The separate test dataset contains 114,538 observations.

The datasets are not distributed in this repository. Obtain them from the original competition page if you are authorized to access them, and follow its data-sharing rules.

## Results

| Model | Validation Macro F1 |
|---|---:|
| Logistic Regression | 0.675715 |
| XGBoost | 0.702664 |
| LightGBM (initial) | 0.713343 |
| LightGBM (tuned) | 0.745003 |

**Reported Kaggle private leaderboard Macro F1:** 0.70649.

LightGBM was selected based on its initial validation performance. The tuned model was evaluated before retraining on all cleaned labelled observations. The validation results and leaderboard score refer to separate evaluation datasets.

## Getting started

1. Install Python and the project dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Obtain the competition data through Kaggle, subject to its access rules.
3. Open the notebook in Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Update the dataset paths in the notebook to match the location of your local files. The original notebook uses Kaggle-specific paths.
5. Run the cells in order.

The repository includes an executed notebook for inspection. Training and hyperparameter search may require substantial time and memory. The dependency list is not a pinned reproduction of the original Kaggle environment, so results may differ across environments.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, LightGBM, and Jupyter Notebook.

## Author

Aditya Anand — IIT Madras BS in Data Science and Applications
