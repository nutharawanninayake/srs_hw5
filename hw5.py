import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, train_test_split, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("nba_players.csv")
X = df[['player_height']]
y = df['pts']

# LOOCV

loo = LeaveOneOut()
loo_errors = []

# Going over every row of the data
for train_idx, val_idx in loo.split(X):

    # Selecting the training rows
    X_train_loo = X.iloc[train_idx]
    X_val_loo   = X.iloc[val_idx]
    y_train_loo = y.iloc[train_idx]
    y_val_loo   = y.iloc[val_idx]

    model_loo = LinearRegression()
    model_loo.fit(X_train_loo, y_train_loo)

    # predicting on the validation example
    pred = model_loo.predict(X_val_loo)

    # error for that prediction
    error = (y_val_loo.values[0] - pred[0]) ** 2

    # saving 
    loo_errors.append(error)

# calculating MSE and RMSE
loo_mse = np.mean(loo_errors)
loo_rmse = np.sqrt(loo_mse)

print("LOOCV RESULTS")
print(f"LOOCV MSE: {loo_mse:.4f}")
print(f"LOOCV RMSE: {loo_rmse:.4f}")
print()


# K-Fold Cross Validation

kf = KFold(n_splits=5, shuffle=True, random_state=42)
kf_errors = []

for train_idx, val_idx in kf.split(X):

    X_train_kf = X.iloc[train_idx]
    X_val_kf   = X.iloc[val_idx]
    y_train_kf = y.iloc[train_idx]
    y_val_kf   = y.iloc[val_idx]

    model_kf = LinearRegression()
    model_kf.fit(X_train_kf, y_train_kf)

    preds = model_kf.predict(X_val_kf)
    mse_fold = mean_squared_error(y_val_kf, preds) # need to calculate mse using entire validation list
    kf_errors.append(mse_fold)

# finding the average of the fold mse
kf_mse = np.mean(kf_errors)
kf_rmse = np.sqrt(kf_mse)

print("K-FOLD RESULTS")
print(f"K-Fold MSE: {kf_mse:.4f}")
print(f"K-Fold RMSE: {kf_rmse:.4f}")