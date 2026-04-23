from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import roc_auc_score, precision_score, recall_score, roc_curve, accuracy_score

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

data = pd.read_csv('german.csv', sep=';')
print(data.head())

X = data.iloc[:, 1:].to_numpy()
y = data.iloc[:, 0].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# масштабируем признаки
scaler = StandardScaler()
X_trainScaled = scaler.fit_transform(X_train)
X_testScaled = scaler.transform(X_test)

plt.hist(y_train, bins=2, edgecolor='k')
plt.xticks([0, 1])
plt.xlabel('Class (0: Non-Creditworthy, 1: Creditworthy)')
plt.ylabel('Count')
plt.title('Distribution of Classes in Training Data')
# plt.show()

# Создание модели Logistic Regression
logistic_regression_model = LogisticRegression(random_state=42)
logistic_regression_model.fit(X_trainScaled, y_train)

# сетка гиперпараметров для дерева решений
param_grid = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10]
}

# создание модели Decision Tree
base_decision_tree_model = DecisionTreeClassifier(random_state=42)

# GridSearchCV с 5-кратной кросс-валидацией, оптимизация по ROC-AUC
grid_search = GridSearchCV(
    estimator=base_decision_tree_model,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

# заменим исходную модель лучшей найденной
decision_tree_model = grid_search.best_estimator_

# выведем лучшие параметры
print("лучшие параметры Decision Tree:", grid_search.best_params_)

# Создание модели K-Nearest Neighbors
knn_model = KNeighborsClassifier()
knn_model.fit(X_trainScaled, y_train)

# предсказание вероятностей и классов для каждой модели

# для Logistic Regression (используем X_testScaled)
y_prob_logistic = logistic_regression_model.predict_proba(X_testScaled)[:, 1]
y_pred_logistic = logistic_regression_model.predict(X_testScaled)

# для Decision Tree (используем X_test)
y_prob_decision_tree = decision_tree_model.predict_proba(X_test)[:, 1]
y_pred_decision_tree = decision_tree_model.predict(X_test)

# для KNN (используем X_testScaled)
y_prob_knn = knn_model.predict_proba(X_testScaled)[:, 1]
y_pred_knn = knn_model.predict(X_testScaled)

# метрики
accuracy_logistic = accuracy_score(y_test, y_pred_logistic)
accuracy_decision_tree = accuracy_score(y_test, y_pred_decision_tree)
accuracy_knn = accuracy_score(y_test, y_pred_knn)

roc_auc_logistic = roc_auc_score(y_test, y_prob_logistic)
roc_auc_decision_tree = roc_auc_score(y_test, y_prob_decision_tree)
roc_auc_knn = roc_auc_score(y_test, y_prob_knn)

precision_logistic = precision_score(y_test, y_pred_logistic)
precision_decision_tree = precision_score(y_test, y_pred_decision_tree)
precision_knn = precision_score(y_test, y_pred_knn)

recall_logistic = recall_score(y_test, y_pred_logistic)
recall_decision_tree = recall_score(y_test, y_pred_decision_tree)
recall_knn = recall_score(y_test, y_pred_knn)

print(f'Accuracy of Logistic Regression: {accuracy_logistic:.4f}')
print(f'Accuracy of Decision Tree: {accuracy_decision_tree:.4f}')
print(f'Accuracy of K-Nearest Neighbors: {accuracy_knn:.4f}\n')

print(f'ROC AUC of Logistic Regression: {roc_auc_logistic:.4f}')
print(f'ROC AUC of Decision Tree: {roc_auc_decision_tree:.4f}')
print(f'ROC AUC of K-Nearest Neighbors: {roc_auc_knn:.4f}\n')

print(f'Precision of Logistic Regression: {precision_logistic:.4f}')
print(f'Precision of Decision Tree: {precision_decision_tree:.4f}')
print(f'Precision of K-Nearest Neighbors: {precision_knn:.4f}\n')

print(f'Recall of Logistic Regression: {recall_logistic:.4f}')
print(f'Recall of Decision Tree: {recall_decision_tree:.4f}')
print(f'Recall of K-Nearest Neighbors: {recall_knn:.4f}')