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
