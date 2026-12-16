import os
import pickle
from pathlib import Path
import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

def load_data():
    # boto3 берет ключи из окружения
    s3 =boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )
    response = s3.get_object(
        Bucket="mlops26-course-bucket",
        Key="prepared/listings.csv",
    )
    with response["Body"] as body:
        return pd.read_csv(body)

def prepare_data(data):
    X = data.drop(columns=["price", "listing_id", "snapshot_date"])
    y = data["price"]
    # группирую по объявлению, чтобы его снимки не попали в обе выборки
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups=data["listing_id"]))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    return X_train, X_test, y_train, y_test

def build_pipeline(X_train):
    categorical = ["room_type",  "property_type", "neighbourhood_cleansed"]
    numeric = X_train.select_dtypes(include="number").columns.tolist()

    # пропуски заполнчю медианой,категории кодирую
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),])
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=10,
            random_state=42,),func=np.log1p,inverse_func=np.expm1,)
    pipeline = Pipeline([("preprocessing", preprocessor),
        ("model", model),])
    return pipeline

def save_model(pipeline, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

def main():
    X_train, X_test, y_train, y_test = prepare_data(load_data())
    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"R^2: {r2_score(y_test, predictions):.3f}")
    # в докере MODEL_PATH будет указывать на файл в общем volume
    model_path = Path(os.environ.get("MODEL_PATH", "model.pkl"))
    save_model(pipeline, model_path)
    print(f"Модель сохранена в {model_path}")
if __name__ == "__main__":
    main()
