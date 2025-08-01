import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error, r2_score, mean_squared_error, \
    mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler
from sklearn.compose import ColumnTransformer

# load data
file = "student_mat_preprocessed.csv"
df = pd.read_csv(file, sep=',')
print(df.head())
corr = df.corr()

# set G3 as the target variable
y = df['G3']
# use all other features as X
X = df.drop(columns=['G3'])

# B2: build the AI/ML algorithm
rf = RandomForestRegressor(n_estimators=100)

# B3: trains the model

# split the data, 80 percent for training and 20 percent for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=8)
# train
rf.fit(X_train, y_train)
# predict on the test data
y_pred = rf.predict(X_test)

# B4: evaluate performance

# return value of the RMSE evaluation metric based on the predictions compared to the actual grade
print("MSE:", round(mean_squared_error(y_test, y_pred),2))
# return value of the MAE evaluation metric based on the predictions compared to the actual grade
print("MAE:", round(mean_absolute_error(y_test, y_pred),2))
# return value of the MAPE evaluation metric based on the predictions compared to the actual grade
print("MAPE:", round(mean_absolute_percentage_error(y_test, y_pred),2))
# return value of the R-squared evaluation metric based on the predictions compared to the grade
print("R2:", round(r2_score(y_test, y_pred),2))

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
