import numpy as np

from src.preprocessing import preproc, feature_engineering


def test_preproc(sample_data):
    result = preproc(sample_data)

    assert result.loc[0, "beds"] == 1
    assert result.loc[2, "bedrooms"] == 1


def test_feature_engineering(sample_data):
    df = preproc(sample_data)
    result = feature_engineering(df)

    assert len(result) == len(df)

    assert "latitude" not in result.columns
    assert "longitude" not in result.columns

    assert result["distance_to_center"].ge(0).all()
    assert result.loc[0, "guests_per_bedroom"] == 2
    assert result.loc[0, "guests_per_bed"] == 2
    assert result.loc[0, "bathrooms_per_guest"] == 0.5

    assert np.isclose(result.loc[0, "minimum_nights"], np.log1p(1))


def test_pipeline_predict(sample_data, trained_pipeline):
    X = sample_data.drop(columns=["listing_id", "snapshot_date", "price"])

    predictions = trained_pipeline.predict(X)

    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()