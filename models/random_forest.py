import numpy as np
from sklearn.ensemble import RandomForestRegressor


def train(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def predict(model, X_test):
    return model.predict(X_test).clip(min=0)


def feature_importance(model, feature_names: list) -> dict:
    return dict(zip(feature_names, model.feature_importances_))
