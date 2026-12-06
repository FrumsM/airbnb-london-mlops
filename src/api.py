import pickle
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = Path("artifacts/model.pkl")


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        app.state.model = pickle.load(f)

    yield


app = FastAPI(
    title="Airbnb London Price Prediction",
    lifespan=lifespan
)


@app.post("/predict")
def predict(listing: Listing):
    X = pd.DataFrame(
        [listing.model_dump()]
    ).fillna(float("nan"))

    prediction = app.state.model.predict(X)[0]

    return {"prediction": float(prediction)}