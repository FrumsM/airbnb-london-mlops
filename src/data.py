import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError


def read_s3_csv(s3, bucket, key):
    """Reads a CSV from S3 and returns a DataFrame."""

    response = s3.get_object(Bucket=bucket, Key=key)

    df = pd.read_csv(response["Body"])

    return df


def read_data(s3, bucket, key, local_path=None):
    """Reads data from S3 with a local fallback."""

    try:
        df = read_s3_csv(s3, bucket, key)

    except (BotoCoreError, ClientError, OSError) as e:
        if local_path is None:
            raise

        print(f"{type(e).__name__}: {e}. Falling back to local file.")
        df = pd.read_csv(local_path)

    return df

def prepare_data(df):
    """Drop duplicates and  provides snapshot_date to datetime format"""
    df = df.drop_duplicates().copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

    return df


def temporal_split(df):
    """Split data into train, val, test"""
    train = df.loc[df["snapshot_date"].eq("2026-03-21")].copy()
    val = df.loc[df["snapshot_date"].eq("2026-06-19")].copy()
    test = df.loc[df["snapshot_date"].eq("2026-09-17")].copy()

    return train, val, test