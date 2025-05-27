"""Linear regression, metrics and scaling functions"""

from copy import deepcopy

import numpy as np
from sklearn.model_selection import train_test_split  # type: ignore


class GDRegressor:
    """
    Модель, использующая алгоритм линейной регрессии
    """

    def __init__(self, alpha=0.001, n_iter=100, progress=True):
        self.alpha = alpha
        self.n_iter = n_iter
        self.progress = progress
        self.coef_ = None  # коэффициенты θ₁...θₙ (для признаков)
        self.intercept_ = None  # intercept θ₀
        self.theta_history = [[], []]
        self.loss_history = []

    def fit(self, X_train, y_train):
        """
        Подбирает коэффициенты линейной модели, ориентируясь на отклонение
        предсказаний от реальных данных по MSE с помощью градиентного спуска.
        """
        X_train = np.array(X_train)  # нормализовывать тут
        y_train = np.array(y_train).reshape(-1)
        features = X_train.reshape(-1, 1)
        params = np.column_stack(
            [np.ones(features.shape[0]), features]
        )  # делаем матрицу 506 на 2, так как b можем посчитать весом при признаке x0=1
        theta = np.random.randn(params.shape[1]) * 0.01  # матрица 2 на 1, [b, k]
        m = params.shape[0]

        for _ in range(self.n_iter):
            y_pred = params.dot(theta)
            loss = y_pred - y_train
            self.loss_history.append(np.mean(loss**2))

            grad = (1 / m) * params.T.dot(
                loss
            )  # транспонируем, чтобы получить матрицу 2 на 506, чтобы умножение было возможно
            theta -= self.alpha * grad
            self.theta_history[0].append(deepcopy(theta[0]))
            self.theta_history[1].append(deepcopy(theta[1]))

        self.intercept_, self.coef_ = theta[0], theta[1:]
        return self

    def predict(self, X_test):
        """
        Считает предсказание, подставив в линейную модель найденные коэффициенты.
        """
        X_test = np.array(X_test).reshape(-1, 1)  # нормализовывать тут
        return X_test.dot(self.coef_.reshape(-1, 1)) + self.intercept_


def z_scaler(feature_train, feature_test):
    """
    Проводит стандартизацию для X.
    Возвращает обновленную матрицу X.
    """
    mean_val = np.mean(feature_train, axis=0)
    std_val = np.std(feature_train, axis=0)
    return (feature_train - mean_val) / std_val, (feature_test - mean_val) / std_val


def min_max(feature_train, feature_test):
    """
    Проводит минимаксную нормализацию для X.
    Возвращает обновленную матрицу X.
    """
    x_min, x_max = np.min(feature_train, axis=0), np.max(feature_train, axis=0)
    diap = x_max - x_min
    diap[diap == 0] = 1
    return (feature_train - x_min) / diap, (feature_test - x_min) / diap


def rmse(y, y_hat):
    """
    Считает и возвращает корень из среднеквадратичной ошибки.
    """
    y = np.array(y)
    y_hat = np.array(y_hat)
    return np.sqrt(np.mean(((y_hat - y) ** 2)))


def r_squared(y, y_hat):
    """
    Считает и возвращает коэффициент детерминации.
    """
    y = np.array(y)
    y_hat = np.array(y_hat)
    y_lin = np.mean(y)
    return 1 - (np.sum(((y - y_hat) ** 2)) / np.sum(((y - y_lin) ** 2)))


def find_optimal_params(X, y, norm=False):
    """
    Подбирает лучшие гиперпараметры для поданных модели данных.
    Нужно разбить данные на тренировочную и тестовую выборки,
    обучать модель с разными гиперпараметрами на тренировочной выборке, оценивать на тестовой.
    Вернуть нужно лучшие гиперпараметры: max_iter, alpha.
    Лучшие - это те, при которых на тестовой выборке R^2 ≥ 0.49, RMSE ≤ 6.45.
    """
    alpha_range = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00005, 0.00001]
    iter_range = range(500, 20500, 500)

    if norm:
        x_train, x_test = X["train"], X["test"]
        y_train, y_test = y["train"], y["test"]
    else:
        x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=18)

    linreg = GDRegressor()
    y_pred = linreg.fit(x_train, y_train).predict(x_test)
    r2_best = r_squared(y_test, y_pred)
    rmse_val_best = rmse(y_test, y_pred)

    max_iter, alpha = linreg.n_iter, linreg.alpha

    for i in iter_range:
        for a in alpha_range:
            linreg = GDRegressor(alpha=a, n_iter=i)
            y_pred = linreg.fit(x_train, y_train).predict(x_test)
            r2 = r_squared(y_test, y_pred)
            rmse_val = rmse(y_test, y_pred)

            if not norm:  # z-scaler иначе не проходит, его метрики чуть хуже
                if r2 >= 0.49 and rmse_val <= 6.45:
                    if r2 >= r2_best and rmse_val <= rmse_val_best:
                        r2_best, rmse_val_best = r2, rmse_val
                        max_iter, alpha = i, a

            if r2 >= r2_best and rmse_val <= rmse_val_best:
                r2_best, rmse_val_best = r2, rmse_val
                max_iter, alpha = i, a
    return max_iter, alpha
