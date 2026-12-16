"""Score every finished benchmark run on its test labels, the same way for every model.

Each model's adapter (outside the repository, in the benchmark work folder) writes
`<work>/<model>/runs/<split>/test_predictions.csv` with columns `row,probability`. The labels are
taken here, from the pairs table and the split files of this folder, so no adapter ever sees them.

    python score_benchmark.py --work path/to/benchmark

Writes `Tables/benchmark_runs.csv` (one row per model and split) and `Tables/benchmark_summary.csv`.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAIRS = REPO / "Model_Inputs/Data_Preparation/processed/m2or_pairs_model.csv"
MODELS = ["plinter", "evolf"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()

    labels = pd.read_csv(PAIRS).Responsive.astype(int).values
    rows = []
    for model in MODELS:
        for run_dir in sorted((args.work / model / "runs").glob("*")):
            predictions_path = run_dir / "test_predictions.csv"
            if not (run_dir / "done").exists() or not predictions_path.exists():
                continue
            split = pd.read_csv(HERE / "splits" / f"{run_dir.name}.csv")
            test_rows = split.row[split.part == "test"].values
            predictions = pd.read_csv(predictions_path).set_index("row").probability
            missing = set(test_rows) - set(predictions.index)
            assert not missing, f"{model} {run_dir.name}: {len(missing)} test rows without a prediction"
            scores = predictions.loc[test_rows].values
            rows.append(dict(model=model, split=run_dir.name.rsplit("_seed", 1)[0],
                             seed=int(run_dir.name.rsplit("_seed", 1)[1]), test_pairs=len(test_rows),
                             roc_auc=roc_auc_score(labels[test_rows], scores),
                             pr_auc=average_precision_score(labels[test_rows], scores)))
    runs = pd.DataFrame(rows)
    (HERE / "Tables").mkdir(exist_ok=True)
    runs.to_csv(HERE / "Tables/benchmark_runs.csv", index=False)
    if len(runs):
        summary = runs.groupby(["split", "model"])[["roc_auc", "pr_auc"]].agg(["mean", "std", "count"]).round(3)
        summary.to_csv(HERE / "Tables/benchmark_summary.csv")
        print(summary)
    else:
        print("no finished runs yet")


if __name__ == "__main__":
    main()
