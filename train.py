from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path("data")
WEIGHT = "Weight Capacity (kg)"
SEED = 17


def read(name):
    df = pd.read_csv(DATA / f"{name}.csv")
    if not df.id.is_unique:
        raise ValueError("Duplicate IDs")
    return df


def features(df):
    return df.drop(columns=["id", "Price"], errors="ignore").copy()


def split(df):
    return train_test_split(df, test_size=.2, random_state=SEED)


def rmse(y, pred):
    return np.sqrt(np.mean(np.square(np.asarray(y) - pred)))


def ridge(train, future):
    cols = features(train).columns.drop(WEIGHT)
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), Ridge(alpha=10))
    return model.fit(train[cols], train.Price).predict(future[cols])


def batches():
    return pd.read_csv(DATA / "training_extra.csv", usecols=[WEIGHT, "Price"],
                       chunksize=200_000)


def aggregate(chunks):
    parts = [chunk.groupby(WEIGHT).Price.agg(["sum", "count"]) for chunk in chunks]
    return pd.concat(parts).groupby(level=0).sum()


def smooth(stats, mean, strength):
    return (stats["sum"] + strength * mean) / (stats["count"] + strength)


def auxiliary(x, stats, mean):
    weight = x[WEIGHT]
    result = x.copy()
    result["support"] = weight.map(stats["count"]).fillna(0)
    for strength in (1, 10):
        table = smooth(stats, mean, strength)
        result[f"mean_{strength}"] = weight.map(table).fillna(mean)
    return result


def encode(x, z):
    x, z = x.copy(), z.copy()
    categories = list(x.select_dtypes("object"))
    for col in categories:
        levels = x[col].dropna().unique()
        for frame in (x, z):
            codes = pd.Categorical(frame[col], categories=levels).codes
            frame[col] = np.where(codes < 0, np.nan, codes)
    return x, z, categories
