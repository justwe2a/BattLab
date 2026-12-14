"""Recompute cycle-scale metrics solely from saved prediction CSV files."""
import argparse
import csv
import json
import math
from pathlib import Path


def recompute(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["cell_id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate cell predictions: {path}")
    errors = []
    for row in rows:
        y, pred = float(row["y_true"]), float(row["y_pred"])
        if row["split"] != "test" or not math.isfinite(y) or not math.isfinite(pred) or y <= 0:
            raise ValueError(f"Invalid prediction row: {row}")
        errors.append({"cell_id": row["cell_id"], "y_true": y, "y_pred": pred,
                       "error": pred-y, "absolute_error": abs(pred-y),
                       "absolute_percentage_error": abs(pred-y)/y*100})
    n = len(errors)
    metrics = {"n_test": n,
               "RMSE": math.sqrt(math.fsum(r["error"]**2 for r in errors)/n),
               "MAE": math.fsum(r["absolute_error"] for r in errors)/n,
               "MAPE_percent": math.fsum(r["absolute_percentage_error"] for r in errors)/n}
    top = sorted(errors, key=lambda r: r["absolute_error"], reverse=True)[:5]
    (path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    with (path.parent / "top5_errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(top[0])); writer.writeheader(); writer.writerows(top)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("artifacts/m1_baseline"))
    args = parser.parse_args()
    files = sorted(args.root.glob("*/predictions.csv"))
    if not files:
        raise FileNotFoundError(f"No predictions found under {args.root}")
    for path in files:
        print(path.parent.name, json.dumps(recompute(path)))


if __name__ == "__main__":
    main()
