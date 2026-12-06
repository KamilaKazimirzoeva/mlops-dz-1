import os
import pickle
from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None

app = FastAPI()
# загружаю пайплайн при запуске api
model_path = Path(os.environ.get("MODEL_PATH", "model.pkl"))
with model_path.open("rb") as file:
    model=pickle.load(file)

@app.post("/predict")
def predict(listing: Listing):
    # собираю таблицу из одного обьявления
    features = pd.DataFrame([listing.model_dump()])
    price=model.predict(features)[0]
    return {"price": float(price)}
