"""Regression models and training-only preprocessing."""

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from src.features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


RANDOM_STATE = 42

MODEL_NAMES = [
    "Median Baseline",
    "Ridge",
    "Random Forest",
    "XGBoost Direct",
    "XGBoost Log",
    "XGBoost Calibrated Log",
]


def make_preprocessor(feature_columns=None):

    if feature_columns is None:
        feature_columns = (
            NUMERIC_FEATURES
            + CATEGORICAL_FEATURES
        )

    numeric = [
        col for col in NUMERIC_FEATURES
        if col in feature_columns
    ]

    categorical = [
        col for col in CATEGORICAL_FEATURES
        if col in feature_columns
    ]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        (
            "categorical",
            categorical_pipeline,
            categorical,
        ),
    ])


def make_model(name, feature_columns=None):

    if name == "Median Baseline":

        estimator = DummyRegressor(
            strategy="median"
        )

    elif name == "Ridge":

        estimator = Ridge(
            alpha=10.0
        )

    elif name == "Random Forest":

        estimator = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=4,
        )

    elif name in [
        "XGBoost Direct",
        "XGBoost Log",
        "XGBoost Calibrated Log",
    ]:

        estimator = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            tree_method="hist",
            n_jobs=4,
            verbosity=0,
        )

    else:
        raise ValueError(
            f"Unknown model: {name}"
        )

    return Pipeline([
        (
            "preprocessor",
            make_preprocessor(feature_columns),
        ),
        ("model", estimator),
    ])


def is_log_model(name):

    return name in [
        "XGBoost Log",
        "XGBoost Calibrated Log",
    ]


def fit_model(model, name, X, y):

    target = (
        np.log1p(y)
        if is_log_model(name)
        else y
    )

    model.fit(X, target)

    return model


def smearing_factor(model, X_calibration, y_calibration):

    log_prediction = model.predict(
        X_calibration
    )

    residuals = (
        np.log1p(
            np.asarray(y_calibration)
        )
        - log_prediction
    )

    factor = float(
        np.mean(np.exp(residuals))
    )

    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(
            "Invalid smearing factor."
        )

    return factor


def predict_cost(
    model,
    name,
    X,
    factor=1.0,
):

    prediction = np.asarray(
    model.predict(X),
    dtype=np.float64,
)

    if is_log_model(name):

        prediction = (
            np.exp(prediction) * factor
            - 1.0
        )

    return np.maximum(
        prediction, 0.0
    )
