import os
import pickle
from pathlib import Path

import boto3
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

from src.data import read_data
from src.pipeline import build_pipeline


def main():
    # 1. Data loading
    load_dotenv()

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_DEFAULT_REGION")
    )

    df = read_data(
        s3,
        os.getenv("S3_BUCKET_NAME"),
        os.getenv("S3_OBJECT_KEY")
    )

    print(f"Dataset shape: {df.shape}")

    # 2. Train/test split
    X = df.drop(columns=["listing_id", "snapshot_date", "price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Outlier filtering
    threshold = y_train.quantile(0.99)

    train_mask = y_train <= threshold
    test_mask = y_test <= threshold

    X_train_filtered = X_train.loc[train_mask]
    y_train_filtered = y_train.loc[train_mask]

    X_test_filtered = X_test.loc[test_mask]
    y_test_filtered = y_test.loc[test_mask]

    print(f"Threshold: {threshold:.2f}")
    print(f"Train removed: {(~train_mask).sum()}")
    print(f"Test removed: {(~test_mask).sum()}")

    # 4. Pipeline training
    numeric_columns = X_train_filtered.select_dtypes(
        include="number"
    ).columns.tolist()

    pipeline = build_pipeline(numeric_columns)

    pipeline.fit(X_train_filtered, y_train_filtered)

    # 5. Model evaluation
    y_pred = pipeline.predict(X_test_filtered)

    print(f"MAE:  {mean_absolute_error(y_test_filtered, y_pred):.4f}")
    print(f"RMSE: {root_mean_squared_error(y_test_filtered, y_pred):.4f}")
    print(f"R²:   {r2_score(y_test_filtered, y_pred):.4f}")

    # 6. Model serialization
    model_path = Path("artifacts/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()