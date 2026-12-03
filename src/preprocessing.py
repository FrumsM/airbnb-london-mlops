import pandas as pd
import numpy as np


def preproc(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()

    X["beds"] = X["beds"].fillna(X["bedrooms"])
    X["bedrooms"] = X["bedrooms"].fillna(X["beds"])

    return X

def feature_engineering(X):
    X = X.copy()

    # Distance to the center of London (km)
    lat_center, lon_center = np.radians([51.5080, -0.1281])

    lat = np.radians(X["latitude"])
    lon = np.radians(X["longitude"])

    a = (
        np.sin((lat - lat_center) / 2) ** 2
        + np.cos(lat) * np.cos(lat_center)
        * np.sin((lon - lon_center) / 2) ** 2
    )

    X["distance_to_center"] = 6371 * 2 * np.arcsin(np.sqrt(a))

    # Relative housing characteristics
    X["guests_per_bedroom"] = (X["accommodates"] / X["bedrooms"].clip(lower=1))

    X["guests_per_bed"] = (X["accommodates"] / X["beds"].clip(lower=1))

    X["bathrooms_per_guest"] = (X["bathrooms"] / X["accommodates"].clip(lower=1))

    # Taking the logarithm
    X["minimum_nights"] = np.log1p(X["minimum_nights"])

    # Removing original coordinates
    X = X.drop(columns=["latitude", "longitude"])

    return X