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


def boosted(x, y, z):
    x, z, cats = encode(x, z)
    model = HistGradientBoostingRegressor(categorical_features=cats, max_iter=110,
                                          max_leaf_nodes=12, l2_regularization=10,
                                          random_state=SEED, early_stopping=False)
    return model.fit(x, y).predict(z)


def candidates(train, future, stats):
    mean = train.Price.mean()
    yield "constant", np.full(len(future), mean)
    yield "ridge", ridge(train, future)
    x, z = features(train), features(future)
    yield "capacity", auxiliary(z, stats, mean).mean_10.to_numpy()
    raw = boosted(x, train.Price, z)
    yield "raw", raw
    enriched = boosted(auxiliary(x, stats, mean), train.Price, auxiliary(z, stats, mean))
    yield "enriched", enriched
    yield "blend", (raw + enriched) / 2


def evaluate(train, valid, stats):
    seen = valid[WEIGHT].isin(stats.index).to_numpy()
    rows = {}
    for name, p in candidates(train, features(valid), stats):
        rows[name] = [rmse(valid.Price, p), rmse(valid.Price[seen], p[seen]),
                      rmse(valid.Price[~seen], p[~seen])]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["rmse", "seen", "unseen"])


def submit(test, pred):
    sample = read("sample_submission")
    if not sample.id.equals(test.id) or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction order or value")
    sample["Price"] = pred
    sample.to_csv("submission.csv", index=False)


def coverage(valid, test, stats):
    return pd.DataFrame({name: frame[WEIGHT].isin(stats.index).value_counts()
                         for name, frame in [("validation", valid), ("test", test)]})


def main():
    df, test = read("train"), read("test")
    train, valid = split(df)
    stats = aggregate(batches())
    scores = evaluate(train, valid, stats)
    scores.to_csv("scores.csv", float_format="%.6f")
    coverage(valid, test, stats).to_csv("coverage.csv")
    best = scores.rmse.idxmin()
    print(scores, best, flush=True)
    submit(test, next(p for key, p in candidates(df, test, stats) if key == best))


if __name__ == "__main__":
    main()
