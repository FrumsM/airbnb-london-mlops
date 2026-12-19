import os
import pickle
from pathlib import Path

import boto3
from dotenv import load_dotenv

from src.data import read_data, prepare_data, temporal_split


def main():

    load_dotenv()

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_DEFAULT_REGION")
    )

    df = read_data(s3, os.getenv("S3_BUCKET_NAME"), os.getenv("S3_OBJECT_KEY"))

    df = prepare_data(df)
    _, df_val, df_test = temporal_split(df)

    drop_cols = ["listing_id", "snapshot_date", "price"]

    artifacts_path = Path("artifacts")

    with open(artifacts_path / "model.pkl", "rb") as f:
        pipeline = pickle.load(f)

    for name, dataset in [("baseline", df_val), ("current", df_test)]:
        
        X = dataset.drop(columns=drop_cols)

        result = dataset[["listing_id", "snapshot_date"]].copy()
        result["prediction"] = pipeline.predict(X)

        output_path = artifacts_path / f"{name}_predictions.csv"

        result.to_csv(output_path, index=False)

        print(f"Saved {len(result)} predictions to {output_path}")


if __name__ == "__main__":
    main()