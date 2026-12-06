import os
import pickle
from pathlib import Path

import boto3
from dotenv import load_dotenv
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

from src.data import read_data, prepare_data, temporal_split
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

    # 2. Preparing and Train/val/test split
    df = prepare_data(df)
    
    df_train, df_val, df_test = temporal_split(df)
    
    drop_cols = ["listing_id", "snapshot_date", "price"]
    
    X_train = df_train.drop(columns=drop_cols)
    y_train = df_train["price"]
    
    X_val = df_val.drop(columns=drop_cols)
    y_val = df_val["price"]
    
    X_test = df_test.drop(columns=drop_cols)
    y_test = df_test["price"]
    
    print(f"Train: {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test: {X_test.shape}")

    # 3. Pipeline training
    numeric_columns = X_train.select_dtypes(
        include="number"
    ).columns.tolist()
    
    pipeline = build_pipeline(numeric_columns)
    pipeline.fit(X_train, y_train)

    # 4. Model evaluation
    for name, X, y in [
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test)
    ]:
        y_pred = pipeline.predict(X)
    
        print(f"\n{name} metrics:")
        print(f"MAE:  {mean_absolute_error(y, y_pred):.4f}")
        print(f"RMSE: {root_mean_squared_error(y, y_pred):.4f}")
        print(f"R²:   {r2_score(y, y_pred):.4f}")

    # 5. Model serialization
    model_path = Path("artifacts/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()