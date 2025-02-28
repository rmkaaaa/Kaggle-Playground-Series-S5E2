# Backpack Price Prediction · S5E2

[Playground Series S5E2](https://www.kaggle.com/competitions/playground-series-s5e2) · Does a repeated weight capacity help estimate the price of a backpack?

## Split and features

A fixed 80/20 split of the 300,000 original examples leaves 60,000 for validation. The 3,694,318 extra rows supply price sums and counts by exact weight capacity. Reading two columns in batches keeps memory use down. Neither original validation prices nor test prices enter these aggregates.

The prior is the fitting sample's mean price. Missing and new capacities get that prior and zero support. The tree model sees two smoothed means, support and the original attributes. ID is excluded. Categorical levels are learned on the fitting rows.

## Holdout RMSE

| Model | All | Matched | Unmatched |
|---|---:|---:|---:|
| Constant | 39.109 | 38.858 | 39.401 |
| Ridge | 39.091 | 38.825 | 39.403 |
| Capacity only | 38.884 | 38.439 | 39.401 |
| Raw trees | 39.073 | 38.812 | 39.377 |
| Enriched trees | **38.842** | **38.389** | **39.368** |
| Average | 38.903 | 38.502 | 39.370 |

[Match counts](coverage.csv) show 32,425 matched validation rows and 108,409 matched test rows. The gain on unmatched bags is just 0.009 versus raw trees. A random split may overstate performance for a catalog of entirely new capacities. [All scores to six decimals](scores.csv).

**Итог.** Дополнительная выборка помогает в основном при совпадении грузоподъёмности. Для итоговых 200 000 строк модель обучается заново на всей основной выборке.

## Reproduce

Place train.csv, training_extra.csv, test.csv, sample_submission.csv under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
