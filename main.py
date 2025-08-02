import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error, r2_score, mean_squared_error, \
    mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor

# load data
file = "student_mat_preprocessed.csv"
df = pd.read_csv(file, sep=',')
print(df.head())
corr = df.corr()

# set G3 as the target variable
y = df['G3']
# use all other features as X
X = df.drop(columns=['G3'])

# Split data 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=8)

# B5: added cross validation in the form of Kfold
results = [] # array to for test scores of each split

kf = KFold(n_splits=5, shuffle=True, random_state=8) # 5 split K-Fold
r2s, rmses, maes = [], [], [] # list to hold each performance metric

# for each split run a mini test
for train_idx, val_idx in kf.split(X_train):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
    model = RandomForestRegressor(n_estimators=100, random_state=8)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_val)
    r2s.append(r2_score(y_val, y_pred))
    rmses.append(root_mean_squared_error(y_val, y_pred))
    maes.append(mean_absolute_error(y_val, y_pred))

    # add performance metrics to the array
    results.append({
        'avg_r2': np.mean(r2s),
        'avg_rmse': np.mean(rmses),
        'avg_mae': np.mean(maes)
    })

# View results
for r in results:
    print(f"R2: {r['avg_r2']:.2f}, RMSE: {r['avg_rmse']:.2f}, MAE: {r['avg_mae']:.2f}")

# B4: evaluate performance
rf = RandomForestRegressor(n_estimators=100, random_state=8)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

print("\n--- Final Evaluation on Holdout Set ---")
print("MSE:", round(root_mean_squared_error(y_test, y_pred), 2))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
# MAPE DOES NOT FIT THE DATASET BECAUSE Y VALUE IS TOO LOW
print("R2:", round(r2_score(y_test, y_pred), 2))

# gauge what features are important to the model
importances = rf.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
importance_df = importance_df.sort_values(by='importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=importance_df.head(15))
plt.title('Top 15 Feature Importances (Random Forest)')
plt.tight_layout()
plt.show()
