# Supplementary Material

The analyses behind the Supplementary Notes and Figures, and the Supplementary Tables.

Set up the environment as in the [main README](../README.md), fetch the predictions
(`python scripts/download_zenodo_data.py`) and run the notebooks of
[`Downstream_Analysis/`](../Downstream_Analysis/README.md) first: the notebooks here read the
tables they write. Each folder holds one notebook, which writes its tables to `Tables/` and its
figures to `Figures/` in that folder. Every figure is 4 x 3 in and takes its type sizes and
colours from `scripts/plotting_functions.py`, as the rest of the repository does.

| Folder | Asks | Used in |
|---|---|---|
| [`model_benchmark/`](model_benchmark/model_benchmark.ipynb) | how the protein-ligand interaction model scores against a published model, a nearest-neighbour lookup, the binding rates alone and Boltz-2, on random, unseen-receptor and unseen-odorant splits | Supplementary Note 1, Supplementary Fig. 1 |
| [`cluster_number/`](cluster_number/cluster_number.ipynb) | why six activation clusters: k from 2 to 12, re-clustering of random subsamples, odorants between clusters, other clustering methods, and a test without any clustering | Supplementary Note 2, Supplementary Fig. 2 |
| [`calling_rule/`](calling_rule/calling_rule.ipynb) | how the calls are made, step by step, and whether the extant and ancestral results hold when they are made with half to twice the calibrated number, with fixed probability cuts, or without the experimental pairs | Supplementary Note 3, Supplementary Figs. 3 to 5 |
| [`model_runs/`](model_runs/model_runs.ipynb) | each training run on its own held-out test pairs, and the results from each of the five runs alone | Supplementary Notes 1 and 3 |
| [`ancestral_confidence/`](ancestral_confidence/ancestral_confidence.ipynb) | the posterior probability of every reconstructed sequence and the bootstrap support of every node | Supplementary Note 4, Supplementary Fig. 6 |

`model_runs` reads the per-run predictions of the Zenodo archive and `ancestral_confidence`
the per-node runs (`python scripts/download_zenodo_data.py --asr`).

`model_benchmark` starts from the scores of finished runs, stored in its `Tables/`, because
retraining the models needs a GPU and each model's own code. `make_splits.py` wrote the splits and
`score_benchmark.py` scored the predictions. The split files and the predictions are in the Zenodo
archive (`python scripts/download_zenodo_data.py --benchmark`); the Boltz-2 cell of the notebook
needs the split files.

`robustness_checks.py` holds what the notebooks share: the other calling rules, and the code
that recomputes the extant and ancestral results on any set of calls, so every check
recomputes a result the same way.

## Supplementary Tables

```bash
python Supplementary_Material/supplementary_tables/build_supplementary_tables.py \
    --out Supplementary_Material/supplementary_tables/Supplementary_Tables.xlsx
```

Writes one tab per Supplementary Table from the tables of `Downstream_Analysis/`,
`Chemicals/results/` and the folders above. Each tab opens with the table's title.
`--legends <file>` replaces the titles with full legends, one paragraph per table starting
with `Supplementary Table N |`.
