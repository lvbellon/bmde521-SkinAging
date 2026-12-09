"""One-off repair of results/tables/gur_women*.csv written before 2026-12-08 12:00 (bug: rows with and without a null
or Spearman were appended with different column sets, so short rows were shifted under the header).
Row layout is recovered from (number of fields, probe), which is unambiguous:
| fields | probe | columns |
|---|---|---|
| 10 | linear | method, probe, auc_women, null_mean, null_sd, p, spearman, spearman_null_mean, spearman_p, seconds |
| 7 | linear | method, probe, auc_women, spearman, spearman_null_mean, spearman_p, seconds |
| 7 | knn | method, probe, auc_women, null_mean, null_sd, p, seconds |
| 4 | knn | method, probe, auc_women, seconds |
Rows already in the fixed 10-column layout are kept. Writes the file back with the fixed columns (a .bak is kept).
Usage: python scripts/repair_gur_women.py results/tables/gur_women.csv
"""
import csv
import shutil
import sys

import pandas as pd

COLS = ["method", "probe", "auc_women", "null_mean", "null_sd", "p", "spearman", "spearman_null_mean", "spearman_p",
        "seconds"]
LAYOUT = {(10, "linear"): COLS, (10, "knn"): COLS,
          (7, "linear"): ["method", "probe", "auc_women", "spearman", "spearman_null_mean", "spearman_p", "seconds"],
          (7, "knn"): ["method", "probe", "auc_women", "null_mean", "null_sd", "p", "seconds"],
          (4, "knn"): ["method", "probe", "auc_women", "seconds"]}


def main(path):
    with open(path) as f:
        lines = list(csv.reader(f))
    rows = []
    for fields in lines[1:]:
        if not fields:
            continue
        if len(fields) == 10:   # fixed layout (or the original full header layout): take as is
            rows.append(dict(zip(COLS, fields)))
            continue
        cols = LAYOUT[(len(fields), fields[1])]
        rows.append(dict(zip(cols, fields)))
    tab = pd.DataFrame(rows).reindex(columns=COLS).replace("", float("nan"))
    for c in COLS[2:]:
        tab[c] = pd.to_numeric(tab[c])
    shutil.copy(path, path + ".bak")
    tab.drop_duplicates(["method", "probe"], keep="last").to_csv(path, index=False)
    print(f"{len(tab)} rows repaired -> {path}")


if __name__ == "__main__":
    main(sys.argv[1])
