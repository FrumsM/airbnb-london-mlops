import numpy as np
import pandas as pd
import pytest

from src.pipeline import build_pipeline


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5, 6],
        "snapshot_date": ["2026-03-21"] * 4 + ["2026-06-19", "2026-09-17"],
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54, 51.55],
        "longitude": [-0.12, -0.13, -0.14, -0.15, -0.16, -0.17],
        "accommodates": [2, 4, 1, 6, 2, 4],
        "bathrooms": [1, 2, 1, 2, np.nan, 1],
        "bedrooms": [1, 2, np.nan, 3, 1, 2],
        "beds": [np.nan, 2, 1, 3, 1, 2],
        "minimum_nights": [1, 2, 3, 1, 2, 3],
        "neighbourhood_cleansed": ["Westminster", "Camden"] * 3,
        "property_type": ["Entire rental unit", "Private room"] * 3,
        "room_type": ["Entire home/apt", "Private room"] * 3,
        "price": [100, 200, 80, 300, 120, 220]
    })


@pytest.fixture
def trained_pipeline(sample_data):
    X = sample_data.drop(columns=["listing_id", "snapshot_date", "price"])
    y = sample_data["price"]

    numeric_columns = X.select_dtypes(include="number").columns.tolist()

    pipeline = build_pipeline(numeric_columns, iterations=5, depth=2, thread_count=1)

    pipeline.fit(X, y)

    return pipeline
