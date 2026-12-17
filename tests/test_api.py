import pickle
import numpy as np

from fastapi.testclient import TestClient

from src import api


def test_predict_endpoint(sample_data, trained_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(trained_pipeline, f)

    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    X = sample_data.drop(columns=["listing_id", "snapshot_date", "price"]).iloc[[1]]

    payload = X.iloc[0].to_dict()
    expected = trained_pipeline.predict(X)[0]

    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "prediction" in response.json()
    assert np.isclose(response.json()["prediction"], expected)
