from io import BytesIO
from unittest.mock import Mock

import pandas as pd

from src.data import read_s3_csv, prepare_data, temporal_split


def test_read_s3_csv(sample_data):
    s3 = Mock()

    s3.get_object.return_value = {
        "Body": BytesIO(sample_data.to_csv(index=False).encode("utf-8"))
    }

    df = read_s3_csv(s3, "test-bucket", "test.csv")

    pd.testing.assert_frame_equal(df, sample_data)

    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="test.csv")

def test_prepare_data(sample_data):
    df = pd.concat([sample_data, sample_data.iloc[[0]]], ignore_index=True)

    result = prepare_data(df)

    assert len(result) == len(sample_data)
    assert result.duplicated().sum() == 0
    assert pd.api.types.is_datetime64_any_dtype(result["snapshot_date"])


def test_temporal_split(sample_data):
    df = prepare_data(sample_data)

    train, val, test = temporal_split(df)

    assert len(train) == 4
    assert len(val) == 1
    assert len(test) == 1

    assert train["snapshot_date"].eq("2026-03-21").all()
    assert val["snapshot_date"].eq("2026-06-19").all()
    assert test["snapshot_date"].eq("2026-09-17").all()