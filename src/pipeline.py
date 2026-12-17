import numpy as np

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from catboost import CatBoostRegressor

from src.preprocessing import preproc, feature_engineering


def build_pipeline(numeric_columns, **model_params):

    fill_beds_transformer = FunctionTransformer(preproc)

    imputer = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_columns)
        ],
        remainder="passthrough",
        verbose_feature_names_out=False
    ).set_output(transform="pandas")

    feature_transformer = FunctionTransformer(feature_engineering)

    encoder = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             ["neighbourhood_cleansed", "room_type"]),
            ("property", OneHotEncoder(
                min_frequency=10,
                handle_unknown="infrequent_if_exist"
            ), ["property_type"])
        ],
        remainder="passthrough"
    )

    catboost_model = TransformedTargetRegressor(
        regressor=CatBoostRegressor(
            verbose=False,
            random_seed=42,
            allow_writing_files=False,
            **model_params
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    preprocessor = Pipeline(
        steps=[
            ("base_preprocessing", fill_beds_transformer),
            ("imputer", imputer),
            ("feature_transformer", feature_transformer),
            ("encoder", encoder)
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", catboost_model)
        ]
    )

    return pipeline