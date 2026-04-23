import numpy as np
import matplotlib.pyplot as plt


class LinearModel:
    def __init__(self, num_features):
        self.num_features = num_features
        self.weights = np.random.randn(num_features) * 0.01
        self.bias = 0.0

    def __call__(self, X):
        return np.dot(X, self.weights) + self.bias


class LinearRegressor(LinearModel):
    def fit(self, X, y, learning_rate=0.01, epochs=100):
        error_history = []
        N = len(y)
        for _ in range(epochs):
            predictions = self.predict(X)
            error = y - predictions
            gradient = - (2 / N) * np.dot(X.T, error)
            self.weights -= learning_rate * gradient
            self.bias -= learning_rate * np.mean(error)
            current_error = ((y - predictions) ** 2).sum()
            error_history.append(current_error)
        return error_history

    def predict(self, X):
        return self(X)


def get_sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


class LinearClassifier(LinearModel):
    def fit(self, X, y, learning_rate=0.01, epochs=100):
        error_history = []
        N = len(y)
        for _ in range(epochs):
            predictions = self(X)
            sigmoid = get_sigmoid(predictions)
            error = y - sigmoid
            gradient = - (1 / N) * np.dot(X.T, error)
            self.weights -= learning_rate * gradient
            self.bias -= learning_rate * np.mean(error)
            current_error = -np.mean(y * np.log(sigmoid) + (1 - y) * np.log(1 - sigmoid))
            error_history.append(current_error)
        return error_history

    def predict(self, X):
        predictions = self(X)
        sigmoid = get_sigmoid(predictions)
        return np.round(sigmoid)

    def predict_proba(self, X):
        predictions = self(X)
        sigmoid = get_sigmoid(predictions)
        return sigmoid


import pandas as pd

data = pd.read_csv('german.csv', sep=';')
print(data.head())
Y = data['Creditability'].values
X = data.drop('Creditability', axis=1).to_numpy()

print(data.describe())

# Вычислите среднее по столбцам.
mean = X.mean(axis=0)

# Вычислите стандартное отклонение по столбцам.
std = X.std(axis=0)

# Нормализуйте данные по столбцам (стандартное масштабирование).
normalized_X = (X - mean) / std

lc = LinearClassifier(num_features=X.shape[1])
history = lc.fit(normalized_X, Y)

epochs = range(1, len(history) + 1)

# Постройте график обучения.
# plt.plot(epochs, history, 'b', label='BCE')
# plt.title('График обучения')
# plt.xlabel('Эпохи')
# plt.ylabel('BCE')
# plt.legend()

# Отобразите график.
# plt.show()

pred = lc.predict(normalized_X)
print('accuracy: ', (pred == Y).sum() / len(Y))

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

Y_binary = (data['Creditability'] == 1).astype(int)

# повторно обучаем модель, используя бинарные метки
lc = LinearClassifier(num_features=X.shape[1])
history = lc.fit(normalized_X, Y_binary)

# строим график обучения для проверки
epochs = range(1, len(history) + 1)
plt.plot(epochs, history, 'b', label='BCE')
plt.title('График обучения')
plt.xlabel('Эпохи')
plt.ylabel('BCE')
plt.legend()
plt.show()

pred = lc.predict(normalized_X)
proba = lc.predict_proba(normalized_X)

# метрики
roc_auc = roc_auc_score(Y_binary, proba)
precision = precision_score(Y_binary, pred)
recall = recall_score(Y_binary, pred)
f1 = f1_score(Y_binary, pred)

print('accuracy: ', (pred == Y_binary).sum() / len(Y_binary))
print(f'ROC-AUC: {roc_auc:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1: {f1:.4f}')