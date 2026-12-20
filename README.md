# When do hypergraphs help node classification?

We compare logistic regression, a multilayer perceptron (MLP), a graph convolutional network (GCN), and a hypergraph neural network (HGNN) on two tasks. In [Cooking200](cooking200.ipynb), we predict a dish’s cuisine from its ingredients. In [CiteSeer](citeseer.ipynb), we predict a paper’s topic from its words and test whether co-citation helps.

**HGNN leads on both datasets when the full catalog is visible during training.** Its advantage over GCN is 11.77 percentage points on Cooking200 and 0.53 points on CiteSeer. When new items can draw information only from the training set and themselves, logistic regression has the highest test macro-F1 in every comparison.

## Results

Test macro-F1 (%) gives each class equal weight. Neural network scores show the mean ± sample standard deviation across initialization seeds 41, 42, and 43. Logistic regression has one score per split. Bold marks the highest score in each row.

| Dataset and setting | Logistic regression | MLP | GCN | HGNN |
|---|---:|---:|---:|---:|
| Cooking200 · Full catalog | 31.53 | 29.94 ± 0.35 | 38.64 ± 0.22 | **50.41 ± 0.78** |
| Cooking200 · Training catalog, same split | **31.53** | 28.92 ± 1.00 | 27.83 ± 0.41 | 31.26 ± 0.58 |
| Cooking200 · Unseen recipes, split 1701 | **32.82** | 29.80 ± 0.50 | 27.08 ± 0.22 | 32.28 ± 0.55 |
| Cooking200 · Unseen recipes, split 1801 | **34.61** | 31.98 ± 0.54 | 27.73 ± 0.31 | 34.18 ± 0.29 |
| CiteSeer · Full catalog | 57.88 | 55.68 ± 0.13 | 61.04 ± 0.26 | **61.57 ± 0.20** |
| CiteSeer · New papers | **57.88** | 55.68 ± 0.13 | 56.51 ± 0.28 | 56.36 ± 0.45 |

These results come from the saved CPU runs in `full` mode. The standard deviations measure sensitivity to initialization on a fixed split. Small differences may change on other splits.

## What can each model see?

In the **full catalog** setting, all features and connections are visible during training. Only training labels contribute to gradient updates. For **new items**, the training catalog stays fixed. Each query can receive messages from training items and itself. Queries cannot exchange messages.

### [Cooking200](cooking200.ipynb)

The dataset contains 7,403 dishes, 2,755 ingredients, and 20 cuisines. Each ingredient defines a hyperedge connecting all dishes that contain it.

- `official` uses the full catalog with 200 training, 200 validation, and 7,003 test dishes.
- `official_train_only` keeps the same split and builds the graph and vocabulary from training dishes alone. This reduces the vocabulary to 828 ingredients. The change in performance reflects both the available features and the way messages travel.
- `new_1701` and `new_1801` also keep identical ingredient sets from crossing split boundaries. Similar recipes can still appear in different partitions.

### [CiteSeer](citeseer.ipynb)

The dataset contains 3,312 papers, 3,703 word features, 1,079 co-citation groups, and six topics. Each hyperedge connects papers cited together by one publication.

The validation and test masks in this DHG release are identical. We keep the 138 training papers and stratify the remaining papers into 300 validation and 2,874 test examples using seed 1701. Only **210 of 2,874** test papers share a group with a training paper. Both settings use the supplied vocabulary and assume co-citations are already observable.

## How the models differ

Logistic regression and MLP use each item’s own features. GCN weights each pair by the number of groups they share and adds a unit self-loop. HGNN weights each shared group by the inverse of its size before vertex normalization. A group of two contributes five times as much to a pair as a group of ten.

Standard HGNN propagation has an exact weighted pairwise representation. The GCN comparison therefore tests specific choices of weights and self-loops. On Cooking200, we also apply a nonlinear activation inside each hyperedge. This variant, `HGNN-edgeReLU`, scores 50.07% in the full catalog.

Both notebooks test what happens when we retain the smallest hyperedges or a random subset of the same size. CiteSeer keeps all text features. Cooking200 replaces ingredient vectors with dish IDs so that removed ingredients cannot remain visible in the input. Compare the `ID-*` runs separately from the main results.

## Run the experiments

The notebooks run independently. Open either notebook on GitHub to inspect the saved figures and tables. To rerun it, upload it to [Google Colab](https://colab.research.google.com/) or start JupyterLab from the repository root in a fresh Python environment.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

1. Open [cooking200.ipynb](cooking200.ipynb) or [citeseer.ipynb](citeseer.ipynb).
2. In the first code cell, choose `MODE = "quick"` to check the pipeline or keep `MODE = "full"` to reproduce the experiment. Restart the kernel after changing modes.
3. Run all cells in order. The first run downloads files from [DHG-data](https://huggingface.co/datasets/iMoonLab/DHG-data) and checks their SHA-256 hashes before loading them. Both notebooks use CUDA when available and otherwise run on CPU.
4. The last cell writes a ZIP archive to `cooking200_runs/` or `paper_runs/`. In Colab, download it before the session ends.

### Model selection and outputs

In full mode, we test depths 2 and 3 with learning rates 0.003 and 0.01. Each run retains the checkpoint with the lowest validation cross-entropy. We select the configuration with the highest validation macro-F1, breaking ties by lower validation loss. We then retrain each selected network with the same three initialization seeds.

Each archive includes per-run scores (`metrics.csv`), settings and package versions (`config.json`), split indices, class probabilities, and figures. Paired differences in percentage points appear in `paired_deltas_pp.csv` for Cooking200 and `paired_macro_f1_points.csv` for CiteSeer.

## Data and references

- DHG datasets · [Cooking200](https://huggingface.co/datasets/iMoonLab/DHG-data/tree/main/datasets/cooking_200) and [CiteSeer](https://huggingface.co/datasets/iMoonLab/DHG-data/tree/main/datasets/cocitation_citeseer)
- Kipf & Welling. [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907)
- Feng et al. [Hypergraph Neural Networks](https://arxiv.org/abs/1809.09401)
