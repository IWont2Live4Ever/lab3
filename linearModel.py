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

data = pd.read_csv('Student_Performance.csv')
print(data.head())

Y = data['Performance Index'].values
X = data.drop('Performance Index', axis=1)
X['Extracurricular Activities'] = X['Extracurricular Activities'].replace({'Yes': 1, 'No': 0})
X = X.to_numpy()

# Вычислите среднее по столбцам.
mean = X.mean(axis=0)

# Вычислите стандартное отклонение по столбцам.
std = X.std(axis=0)

# Нормализуйте данные по столбцам (стандартное масштабирование).
normalized_X = (X - mean) / std

# Нормализуйте и выходные данные
normalized_Y = (Y - Y.mean()) / Y.std()

lr = LinearRegressor(num_features=X.shape[1])
history = lr.fit(normalized_X, normalized_Y)

epochs = range(1, len(history) + 1)

# Постройте график обучения.
plt.plot(epochs, history, 'b', label='MSE')
plt.title('График обучения')
plt.xlabel('Эпохи')
plt.ylabel('MSE')
plt.legend()

# Отобразите график.
plt.show()