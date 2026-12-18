# Gene duplication shaped the origin and evolution of the vertebrate olfactory combinatorial code

[![Preprint](https://img.shields.io/badge/preprint-bioRxiv-b31b1b)](https://doi.org/10.64898/2026.08.31.747588)
[![Zenodo](https://img.shields.io/badge/zenodo-10.5281%2Fzenodo.25233699-1682D4)](https://doi.org/10.5281/zenodo.25233699)
[![Model](https://img.shields.io/badge/model-PLinter-blueviolet)](https://github.com/cgenomicslab/PLinter)
[![Data](https://img.shields.io/badge/data-M2OR-informational)](https://m2or.chemsensim.fr/)

This repository contains all necessary scripts to reproduce the analysis presented in [Zirdeli et al., 2026 (bioRxiv)](https://doi.org/10.64898/2026.08.31.747588).

A model trained on measured receptor–odorant bioassays predicts a binding probability for
every receptor × odorant pair.

![Project schema](olfaction_logo.png)

---

## Running it

```bash
git clone https://github.com/cgenomicslab/olfactory-receptors.git
cd olfactory-receptors

conda env create -f olfaction-env.yaml
conda activate olfactory-receptors

python scripts/download_zenodo_data.py
python scripts/check_reproducibility.py
```

`check_reproducibility.py` says whether every figure can be redrawn and every analysis rerun.
After rerunning the notebooks, `python scripts/compare_tables.py` says whether the tables came
out the same as the committed ones.

---

## What is where

```
Data/                  the M2OR bioassay pairs, as downloaded
Model_Inputs/          what the model reads: the modelling table, and the embeddings
Phylogenetic_Analysis/ alignments and trees
Ancestral_Receptor_
  Reconstruction/      the 432 reconstructed ancestral sequences
Downstream_Analysis/   what the predictions say
Chemicals/             odorants against a natural-product background
Structures/            predicted structures of four ancestors and their binding sites
Supplementary_Material/ the analyses behind the Supplementary Notes and Tables
scripts/               download, checks, shared code
```

---

## The data flow

```
   M2OR bioassays                        odorant SMILES
   (52,175 pairs)                        (754 molecules)
         |                                      |
         v                                      v
  receptor sequences  --> ESM-C 300M      MoLFormer
         |                (960-d)          (768-d)
         |                    \              /
         |                     \            /
   Phylogenetic_Analysis         [ binding model ]  -- 5 runs
   433 human ORs                        |
         |                              v
         v                    median probability per pair
   Ancestral_Receptor_               /        \
   Reconstruction         ASR matrix          reference matrix
   432 nodes              (432 x 754)         (584 x 754)
                                   \          /
                                    v        v
                              Downstream_Analysis
```

---

## Data and citation

Large files are archived on Zenodo at
[10.5281/zenodo.25233699](https://doi.org/10.5281/zenodo.25233699) (version 2), with a SHA-256 for
each in [`zenodo_manifest.json`](zenodo_manifest.json). The DOI
[10.5281/zenodo.22178952](https://doi.org/10.5281/zenodo.22178952) always points to the
latest version. `download_zenodo_data.py` checks the files on arrival.

Two more archives of the record, each with its own README:

- `--trees`: the 584 six-species receptors aligned with six methods, and every tree and bootstrap
  file behind Fig. 1d and the Extended Data trees.
- `--benchmark`: Supplementary Note 1.2. The split files, the predictions of every model on them,
  the Boltz-2 runs, the scoring code and the tables.

Code is released under [`LICENSE`](LICENSE).
