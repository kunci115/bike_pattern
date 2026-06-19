from xgboost import XGBRegressor


def train(X_train, y_train):
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return model


def predict(model, X_test):
    return model.predict(X_test).clip(min=0)


def feature_importance(model, feature_names: list) -> dict:
    return dict(zip(feature_names, model.feature_importances_))
