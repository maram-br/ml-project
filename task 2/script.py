from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.utils import class_weight
import numpy as np
# fetch dataset 
covertype = fetch_ucirepo(id=31) 
  
X = covertype.data.features 
y = covertype.data.targets 
  
"""print(X.head())
print(y.head())

print(X.shape, y.shape)

print(X.isnull().sum())"""

# Check for missing values
print("Missing target values:", y.isnull().sum())

# Drop missing rows if any
mask = y.notnull()
X = X[mask]
y = y[mask]

y = y.astype(int) - 1
print(y.value_counts())

print(y.head())
print(y.nunique())  

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


xgb_model = XGBClassifier(
    objective='multi:softprob',
    num_class=y.nunique(),
    eval_metric='mlogloss',
    use_label_encoder=False,
    random_state=42
)


weights = class_weight.compute_sample_weight(
    class_weight='balanced', y=y_train
)
xgb_model.fit(X_train, y_train, sample_weight=weights)
y_pred = np.argmax(xgb_model.predict_proba(X_test), axis=1)


# Classification report
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


importance = xgb_model.feature_importances_
features = X.columns
importance_df = pd.DataFrame({'Feature': features, 'Importance': importance}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(12,8))
sns.barplot(x='Importance', y='Feature', data=importance_df.head(20)) 
plt.title("Top 20 Feature Importances")
plt.show()
