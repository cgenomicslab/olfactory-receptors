"""Write the train/validation/test splits every model of the benchmark is trained and tested on.

Three kinds of split, five seeds each, over the 52,175 M2OR observations the paper's model was
trained on (Model_Inputs/Data_Preparation/processed/m2or_pairs_model.csv):

- random:            stratified 80/10/10 by label, built exactly as the paper's model builds its
                     splits (train_test_split, seed = run);
- unseen_receptors:  80/10/10 of UniProt accessions, so a receptor and its mutants are never split
                     between training and test;
- unseen_odorants:   80/10/10 of odorants.

`splits/<kind>_seed<k>.csv` holds one row per observation: its row number in the pairs table and
the part it belongs to. `--materialize DIR` also writes the full train/val/test tables (sequence,
SMILES, label) into DIR for the model adapters; they are large and are not kept in the repository.

    python make_splits.py
    python make_splits.py --materialize /path/to/work
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

REPO = Path(__file__).resolve().parents[2]
PAIRS = REPO / "Model_Inputs/Data_Preparation/processed/m2or_pairs_model.csv"
SPLITS = Path(__file__).resolve().parent / "splits"
SEEDS = range(5)


def random_split(labels, seed):
    """The paper's split: 80% training, the rest halved into validation and test, stratified by label."""
    rows = np.arange(len(labels))
    train, held_out = train_test_split(rows, test_size=0.2, stratify=labels, random_state=seed)
    validation, test = train_test_split(held_out, test_size=0.5, stratify=labels[held_out], random_state=seed)
    return train, validation, test


def grouped_split(groups, seed):
    """80/10/10 of the groups (receptors or odorants); every observation follows its group."""
    rows = np.arange(len(groups))
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train, held_out = next(outer.split(rows, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    validation_part, test_part = next(inner.split(held_out, groups=groups[held_out]))
    return train, held_out[validation_part], held_out[test_part]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--materialize", type=Path, help="also write full train/val/test tables here")
    args = parser.parse_args()

    pairs = pd.read_csv(PAIRS)
    labels = pairs.Responsive.values.astype(int)
    SPLITS.mkdir(exist_ok=True)
    summary = []
    for seed in SEEDS:
        for kind, parts in [("random", random_split(labels, seed)),
                            ("unseen_receptors", grouped_split(pairs["UniProt ID"].values, seed)),
                            ("unseen_odorants", grouped_split(pairs["smiles_id"].values, seed))]:
            part_of = np.empty(len(pairs), dtype=object)
            for name, rows in zip(["train", "val", "test"], parts):
                part_of[rows] = name
            split = pd.DataFrame({"row": np.arange(len(pairs)), "part": part_of})
            split.to_csv(SPLITS / f"{kind}_seed{seed}.csv", index=False)
            for name, rows in zip(["train", "val", "test"], parts):
                summary.append(dict(kind=kind, seed=seed, part=name, pairs=len(rows),
                                    positives=int(labels[rows].sum())))
            if args.materialize:
                folder = args.materialize / f"{kind}_seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                table = pairs[["seq_id", "UniProt ID", "Sequence", "smiles_id", "SMILES", "Responsive"]].copy()
                table.insert(0, "row", np.arange(len(pairs)))
                for name in ["train", "val", "test"]:
                    table[part_of == name].to_csv(folder / f"{name}.csv", index=False)
    pd.DataFrame(summary).to_csv(SPLITS / "summary.csv", index=False)
    print(pd.DataFrame(summary).pivot_table(index=["kind", "seed"], columns="part", values="pairs"))


if __name__ == "__main__":
    main()
