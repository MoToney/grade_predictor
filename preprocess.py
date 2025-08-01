import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

from scipy.stats import chi2_contingency
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler
from sklearn.compose import ColumnTransformer

# load data
url = "C:/Users/maurice/OneDrive/Desktop/student-mat.csv"
df = pd.read_csv(url, sep=';')

# list of all categorical features that have binary values
binary_features = ['school', 'sex', 'address', 'famsize', 'Pstatus',
                   'schoolsup', 'famsup', 'paid', 'activities',
                   'nursery', 'higher', 'internet', 'romantic']
# list of all categorical features with multiple values
multi_features = ['Mjob', 'Fjob', 'reason', 'guardian']
# list of all numerical features that should be scaled using RobustScaler due to outliers
robust_features = ['absences', 'failures', 'Dalc', 'traveltime']

""" list of all numerical features that should be scaled using StandardScaler due to normal distribution
excluded G1 and G2 because these will leak data because they are extremely correlated to the target G3 """
standard_features = ['studytime', 'Walc', 'age', 'goout', 'Fedu',
                     'freetime', 'Medu','health', 'G3', 'famrel']

# pipeline to encode binary features using Ordinal Encoding
ordinal_pipeline = Pipeline([
    ('encoder', OrdinalEncoder())
])
# pipeline to encode multi-valued categorical features using One Hot Encoding
onehot_pipeline = Pipeline([
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
# pipeline to scale numerical features using RobustScaler and handle missing values
robust_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', RobustScaler())
])
# pipeline to scale numerical features using StandardScaler and handle missing values
standard_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

# apply the scaling and encoding to the applicable features
preprocessor = ColumnTransformer([
    ('ordinal', ordinal_pipeline, binary_features),
    ('onehot', onehot_pipeline, multi_features),
    ('robust', robust_pipeline, robust_features),
    ('standard', standard_pipeline, standard_features)
])

# transform dataframe
X_transformed = preprocessor.fit_transform(df)

# get all column names and add them to the new dataframe to preserve the labels
ordinal_names = preprocessor.named_transformers_['ordinal']['encoder'].get_feature_names_out(binary_features).tolist()
onehot_names = preprocessor.named_transformers_['onehot']['encoder'].get_feature_names_out(multi_features).tolist()
all_feature_names = ordinal_names + onehot_names + robust_features + standard_features

df_transformed = pd.DataFrame(X_transformed, columns=all_feature_names)
print(df_transformed.head())
print(df_transformed.columns.tolist())

# visualize the scaled numeric features
"""scaled_numeric_features = robust_features + standard_features
plt.figure(figsize=(14, 8))
sns.boxplot(data=df_transformed[scaled_numeric_features], orient="h")
plt.title("Boxplots of Scaled Numeric Features")
plt.tight_layout()
plt.show()"""

# plot histograms for each numeric feature
"""
df[numeric_features].hist(bins=15, figsize=(15, 10), layout=(4, 4))
plt.tight_layout()
plt.show()

# Plot boxplots to visualize outliers
plt.figure(figsize=(15, 8))
sns.boxplot(data=df[numeric_features], orient="h")
plt.title("Boxplots of Numeric Features")
plt.tight_layout()
plt.show()

skewness = df[numeric_features].skew()
print(skewness.sort_values(ascending=False))"""

df_transformed.to_csv("student_mat_preprocessed.csv", index=False)