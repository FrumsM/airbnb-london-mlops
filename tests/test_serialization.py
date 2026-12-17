import pickle
import numpy as np

def test_pipeline_serialization(sample_data, trained_pipeline, tmp_path):
    X = sample_data.drop(columns=["listing_id", "snapshot_date", "price"])

    predictions_before = trained_pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(trained_pipeline, f)

    with open(model_path, "rb") as f:
        loaded_pipeline = pickle.load(f)

    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(predictions_before, predictions_after)