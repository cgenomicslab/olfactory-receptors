# The combinatorial code

Which odorants the receptor lineages detect together through time, from the common ancestor
(node 0) to the 433 human receptors.

Fetch the predictions first (`python scripts/download_zenodo_data.py`) and run `extant_receptors/e02`
(panels g–j read its odour clusters), then run the notebooks in order: `k02` reads the first
detections and the tree written by `k01`. They write tables to `results/` and one figure per panel to
`figures/`, at the size it is printed.

| Notebook | Computes | Writes `results/` | Panels of the combinatorial-code figure |
|---|---|---|---|
| [`k01_code_through_time`](k01_code_through_time.ipynb) | parent–child ligand overlap; the tree and the lineages of each class through time; odorants detected by the lineages present, by class and by one or several receptors, with the ligand change placed at random on each branch; classes against shuffled class labels; first detection of every odorant | `parent_child_overlap.csv`, `parent_child_fit.csv`, `tree_branches.csv`, `trajectory.csv`, `class_label_shuffle.csv`, `first_detection.csv` | a–f |
| [`k02_code_by_cluster`](k02_code_by_cluster.ipynb) | by odour cluster: receptors per odorant, measured response, measured responding receptors, time of first detection | `cluster_summary.csv` | g–j |

The drawing functions are in `Downstream_Analysis/scripts/combinatorial_figures.py`; the tree, the
time axis and the call matrices come from `ancestral_sets.py`.

Calls: the ancestors have no measurements, so in the time analysis (panels a–f and j) the extant
receptors are not given theirs either. Ancestors and extant receptors are both the density fill of
the model's predictions (`density_grid` in `ancestral_sets.py`). Panels g–i describe the extant
receptors alone: g uses the hybrid matrix of Fig. 2 (the measured M2OR value written over every
tested pair, `overlay_grid`), h and i the measurements alone.
