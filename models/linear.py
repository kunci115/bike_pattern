import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train(X_train, y_train):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])
    pipeline.fit(X_train, np.log1p(y_train))
    return pipeline


def predict(pipeline, X_test):
    log_preds = pipeline.predict(X_test)
    return np.expm1(log_preds).clip(min=0)
