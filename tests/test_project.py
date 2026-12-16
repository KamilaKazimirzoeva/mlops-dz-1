import pickle
import runpy
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
import train
@pytest.fixture
def listings():
    return pd.DataFrame({"listing_id": [1, 1, 2, 2, 3, 3, 4, 4],
        "snapshot_date": ["2026-03-21", "2026-06-19"] * 4,
        "latitude": [51.52] * 8,
        "longitude": [-0.14] * 8,
        "accommodates": [2, 2, 3, 3, 4, 4, 2, 2],
        "bathrooms": [1.0, np.nan, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
        "bedrooms": [1, 1, 2, 2, 2, 2, 1, 1],
        "beds": [1, 1, 2, 2, 3, 3, 1, 1],
        "minimum_nights": [2] * 8,
        "neighbourhood_cleansed": ["Westminster"] * 8,
        "property_type": ["Entire rental unit"] * 8,
        "room_type": ["Entire home/apt"] * 8,
        "price": [120, 130, 170, 175, 200, 220, 135, 140]})

@pytest.fixture
def fitted_pipeline(listings):
    X_train, X_test, y_train, _ = train.prepare_data(listings)
    pipeline = train.build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    return pipeline, X_test
def test_read_and_prepare_data(monkeypatch, listings):
    # подменяю ответ S3 маленьким csv
    s3 = Mock()
    s3.get_object.return_value = {"Body": BytesIO(listings.to_csv(index=False).encode())}
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=s3))
    data = train.load_data()
    pd.testing.assert_frame_equal(data, listings)
    s3.get_object.assert_called_once_with(Bucket= "mlops26-course-bucket", Key="prepared/listings.csv")

    X_train, X_test, y_train, y_test = train.prepare_data(data)
    assert set(X_train.columns) == set(listings.columns) - {"price", "listing_id", "snapshot_date"}
    pd.testing.assert_series_equal(y_train, listings.loc[X_train.index, "price"])
    pd.testing.assert_series_equal(y_test, listings.loc[X_test.index, "price"])
    assert set(X_train.index) | set(X_test.index)== set(listings.index)
    #снимки одного объявления должны быть в 1й выборке
    assert not set(listings.loc[X_train.index, "listing_id"]) & set(listings.loc[X_test.index, "listing_id"])

def test_pipeline_transforms_and_predicts(fitted_pipeline):
    pipeline, X_test = fitted_pipeline
    features = X_test.copy()
    features["bathrooms"] = np.nan
    features["property_type"] = "новый тип"
    transformed = pipeline.named_steps["preprocessing"].transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    assert np.isfinite(transformed).all()
    predictions = pipeline.predict(features)
    assert predictions.shape == (len(features),)
    assert np.isfinite(predictions).all()

def test_saved_pipeline_predicts_the_same(tmp_path, fitted_pipeline):
    pipeline, X_test = fitted_pipeline
    path = tmp_path / "artifacts" / "model.pkl"
    train.save_model(pipeline, path)
    assert path.is_file()
    with path.open("rb") as file:
        loaded = pickle.load(file)
    np.testing.assert_allclose(loaded.predict(X_test), pipeline.predict(X_test))

def test_predict_api(tmp_path, monkeypatch, fitted_pipeline):
    pipeline, X_test= fitted_pipeline
    path = tmp_path / "model.pkl"
    train.save_model(pipeline, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    # api читает временн модель при запуске
    api = runpy.run_path(str(Path(__file__).resolve().parents[1]/ "app.py"))["app"]
    row = X_test.iloc[[0]].copy()
    row["bathrooms"] = 1.0
    with TestClient(api) as client:
        response = client.post("/predict", json=row.iloc[0].to_dict())
    assert response.status_code == 200
    assert response.json()["price"] == pytest.approx(pipeline.predict(row)[0])
