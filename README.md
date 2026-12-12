# Predicting a user's star rating for a restaurant (CS6220 project)

A 5-class softmax logistic regression predicts the star rating (1-5) a Yelp user gives a restaurant on a given date,
from point-in-time features only (data dated strictly before the review). The report is `report/report.pdf`;
every number in it is produced by the scripts in `src/scripts/`.

## Requirements

- Python 3.13 (results produced with 3.13.7) and the pinned packages in `requirements.txt`.
- About 16 GB of RAM: `04_model.py` peaks at about 11.5 GB (macOS peak memory footprint), `01_ingest.py` at about
  6.4 GB, `06_importance.py` at about 5.9 GB.
- About 15 GB of free disk: 9.3 GB of raw JSON, 2.7 GB of Parquet in `data/parquet/`, plus DuckDB spill files.
- For the report: a TeX distribution with `pdflatex` and `latexmk` and the packages geometry, amsmath, fancyvrb,
  upquote, graphicx, booktabs, array, caption, placeins and hyperref (all in TeX Live).

```sh
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Data

Download the Yelp Open Dataset (https://www.yelp.com/dataset) and put its five JSON files in `data/` under these
exact names (`data/` is git-ignored except for `.gitkeep`):

```
data/yelp_academic_dataset_business.json
data/yelp_academic_dataset_checkin.json
data/yelp_academic_dataset_review.json
data/yelp_academic_dataset_tip.json
data/yelp_academic_dataset_user.json
```

`01_ingest.py` reads business, review, user and check-in; `00_describe.py` streams all five (record counts and sizes
for the report); `05_meaningfulness.py` scans `user.json` for the profiles of six example users. The parsers read
both one-object-per-line files (the official release) and files with pretty-printed objects.

## Run order

Run from the repository root (each script finds the repo from its own path). Times are wall-clock on a 16 GB
laptop.

| Step | Script | Reads | Writes | Time |
|---|---|---|---|---|
| 1 | `src/scripts/01_ingest.py` | raw JSON | `data/parquet/{business,reviews,reviews_full,users,checkin}.parquet`, `results/ingest.json` | ~26 s |
| 2 | `src/scripts/00_describe.py` | raw JSON, Parquet | `results/describe.json`, `report/records.tex`, 3 data figures | ~15 s |
| 3 | `src/scripts/02_features.py` | Parquet | `data/parquet/features_{train,val,test}.parquet`, `results/feature_groups.json` | ~25 s |
| 4 | `src/scripts/03_baselines.py` | features | `results/baselines.json`, `results/test_pred_baseline.parquet` | ~3 s |
| 5 | `src/scripts/04_model.py` | features, baselines | `results/{learning_curve.csv,tuning.csv,model.json,model.pkl,*_pred.parquet}`, 4 figures | ~200 s |
| 6 | `src/scripts/05_meaningfulness.py` | features, predictions, `user.json` | `results/{meaningfulness.json,groups.csv,confident_wrong.json}`, `report/examples.tex`, 3 figures | ~9 s |
| 7 | `src/scripts/06_importance.py` | features, `model.pkl` | `results/{ablation.json,importance.csv,coefficients.json,importance_summary.json}`, 2 figures | ~27 s |
| 8 | `src/scripts/07_report_numbers.py` | `results/` | `report/results.tex`, `report/tab_{results,tuning,ablation}.tex` | <1 s |
| 9 | `cd report && latexmk -pdf report.tex` | all of `report/` | `report/report.pdf` | |

`00` needs only `01`'s output (it is numbered 00 because it describes the data); `00` and `02` are independent of each
other, as are `05` and `06`. `07` must run last because it reads every results file; it also asserts the claims
the report makes in words (best baseline, superlatives, sign checks), so a changed result fails loudly instead of
leaving stale text. A missing figure or generated `.tex` file is a LaTeX error.

```sh
for s in 01_ingest 00_describe 02_features 03_baselines 04_model 05_meaningfulness 06_importance 07_report_numbers; do
  .venv/bin/python src/scripts/$s.py || break
done
cd report && latexmk -pdf -interaction=nonstopmode report.tex
```

## Reproducibility notes

- Seeds are fixed (`SEED = 0` in `src/scripts/common.py`), and the train/validation/test split is by date
  (validation from 2019-09-15, test from 2020-11-14). Re-running reproduces every reported number.
- `05_meaningfulness.py` draws six confidently wrong test reviews at random and attaches a hand-written note to each,
  keyed by review id. If a change in the pipeline draws other reviews, the script prints their texts and exits with
  `NOTE MISSING` instead of attaching wrong notes.
- DuckDB writes Parquet without preserving row order, so the byte sizes of `reviews.parquet` and `users.parquet`
  can differ by a few kilobytes between runs; the sizes the report prints (GB to two decimals) do not change.
- Large outputs (`data/`, `results/*.parquet`, `results/model.pkl`) are git-ignored; the JSON/CSV results, figures
  and generated `.tex` files are small enough to keep in the repository.
