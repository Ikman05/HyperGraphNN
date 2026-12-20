# When do hypergraphs help node classification?

**AI Through the Lens of Mathematics — final team project**

We study when relations between groups of objects improve node classification beyond the objects' own features and ordinary pairwise relations. We use two real hypergraphs: recipes grouped by ingredients (Cooking200) and papers grouped by co-citations (CiteSeer).

The main finding is conditional. With few training labels and the complete catalog visible, standard HGNN improves test macro-F1 over our GCN baseline by **11.77 percentage points on Cooking200** and **0.53 points on CiteSeer**. When each arriving item can consult only a training catalog, logistic regression is the strongest macro-F1 baseline in these shallow-model comparisons. Deep models with separate hyperedge neurons show small, dataset-dependent gains, and deleting hyperedges while keeping features fixed does not always reduce macro-F1 monotonically.

## 1. Repository guide

Each experiment is a self-contained notebook with saved outputs. Start with the two consolidated notebooks, then open the deep experiments for architectural and structural ablations.

| Notebook | Purpose |
|---|---|
| [cooking200.ipynb](cooking200.ipynb) | Main Cooking200 study: full catalog, arriving recipes, duplicate-aware splits, and a structure-only ID ablation. |
| [citeseer.ipynb](citeseer.ipynb) | Main CiteSeer study: repaired split, full catalog, arriving papers, fixed-text co-citation ablation. |
| [cooking200_100_layers (1).ipynb](<cooking200_100_layers (1).ipynb>) | 100-layer residual models and HNHN-inspired architectures on Cooking200, 50/25/25 split, random structure removal. |
| [citeseer_100_layers (1).ipynb](<citeseer_100_layers (1).ipynb>) | 100-layer residual models and fixed-text HNHN ablation on CiteSeer, 50/25/25 split. |
| [cooking200_4_layers.ipynb](cooking200_4_layers.ipynb) | Four-layer residual models and two nested deletion strategies at 10% intervals. |
| [cooking200_10_layers.ipynb](cooking200_10_layers.ipynb) | Earlier ten-layer Cooking200 experiment. Exploratory predecessor to the revised residual implementation. |
| [cooking200_comparison TESTED.ipynb](<cooking200_comparison TESTED.ipynb>) | Earlier working comparison notebook, largely superseded by `cooking200.ipynb`. |
| [citeseer_paper_classification_TESTED.ipynb](citeseer_paper_classification_TESTED.ipynb) | Earlier working CiteSeer notebook, largely superseded by `citeseer.ipynb`. |
| [cooking200_pilot (1).ipynb](<cooking200_pilot (1).ipynb>) | Initial single-seed, node-ID-based structural experiment. Kept for historical context. |

The four- and ten-layer executed notebooks are supplied alongside this updated README and should be added to the repository root. They were completed separately from the original repository archive.

## 2. Data and prediction tasks

| | Cooking200 | CiteSeer (co-citation) |
|---|---:|---:|
| Nodes | 7,403 dishes | 3,312 papers |
| Hyperedges | 2,755 ingredients | 1,079 co-citation groups |
| Classes | 20 cuisines | 6 research topics |
| Input features | Binary ingredient indicators | 3,703 text features |
| Memberships after within-edge deduplication | 54,975 | 3,453 |
| Isolated nodes in original incidence | 0 | 1,854 |

A Cooking200 hyperedge connects all dishes that contain an ingredient. A CiteSeer hyperedge connects papers cited together by a publication. The labels are node-level classes, so the task is supervised node classification. Cooking ingredients serve both as node features and as the source of hypergraph structure; CiteSeer has a separate text feature matrix.

Both data sets are loaded from [DHG-data](https://huggingface.co/datasets/iMoonLab/DHG-data). The consolidated and deep notebooks verify the SHA-256 hashes of downloaded files before loading. For Cooking200, five repeated ingredient memberships are removed within hyperedges. CiteSeer's supplied validation and test masks coincide, so the shallow experiment preserves its original 138 training nodes and creates disjoint validation and test partitions of 300 and 2,874 nodes.

## 3. Mathematical models

Let `H` be the binary node-by-hyperedge incidence matrix, `X` the node features, `D_v` the diagonal node-degree matrix and `D_e` the diagonal hyperedge-size matrix. With unit hyperedge weights, the standard HGNN operator is

```text
P_H = D_v^(-1/2) H D_e^(-1) H^T D_v^(-1/2).
```

This operation first collects normalized node features into each hyperedge and then distributes them back to nodes. Our implementation gives isolated nodes the identity fallback. The corresponding clique GCN uses pairwise co-membership counts with one self-loop per node, symmetrically normalized. Logistic regression and MLP use only the node features.

The standard HGNN can be written as weighted pairwise propagation because `(H D_e^(-1) H^T)[i,j]` is the sum of `1 / |e|` over groups containing both nodes. The GCN versus HGNN comparison therefore compares specific operators and normalizations. To investigate nonlinear processing within a group, we also implement:

- **HGNN-edgeReLU:** ReLU between node-to-edge and edge-to-node propagation.
- **HNHN:** separate trainable edge and node transformations with mean aggregation, edge ReLU, residual connections and LayerNorm.
- **HNHN-linearEdge:** the same HNHN-inspired model with the edge ReLU disabled.

HNHN is inspired by the published architecture and uses our own residual, mean-aggregation implementation. It has additional trainable edge weights, so equal depth and width do not imply equal parameter counts. At 100 layers, Cooking200's MLP/GCN/HGNN/HGNN-edgeReLU have 597,908 parameters and the HNHN variants have 1,005,588; the CiteSeer counts are 657,670 and 1,065,350 respectively. The residual branch in the revised deep models is scaled by `1 / sqrt(depth - 2)`.

Under a vertex permutation `Q`, incidence and features become `Q H` and `Q X`. The degree matrices transform accordingly, giving `P_H' = Q P_H Q^T` and `P_H' Q X = Q P_H X`. Shared feature transforms and pointwise activation preserve this equivariance. The notebooks include toy operator, gradient, empty-structure and arriving-query isolation checks, with deep notebooks additionally checking finite outputs and zero HNHN messages for isolated vertices. A separate toy permutation check of the HGNN propagation formula gave a maximum absolute residual of approximately `5.55e-17` in float64.

## 4. Experimental protocols

### A. Small-label-budget comparison (2–3 layers)

- **Full catalog (transductive):** all node features and memberships are observable; only training labels contribute to gradient updates.
- **Arriving item:** use the training catalog as a fixed reference. A query may receive messages from training nodes and itself. Queries cannot exchange messages or alter the reference embeddings.
- **Cooking200:** official split has 200 train, 200 validation and 7,003 test dishes. `official_train_only` uses the same split with a training-only vocabulary (828 ingredients). `new_1701` and `new_1801` additionally group identical recipes to avoid exact ingredient-set overlap across partitions. Some similar recipes can still cross partitions.
- **CiteSeer:** repaired split has 138/300/2,874 papers. Both settings use the supplied text vocabulary; co-citations are assumed observable. Only 210 test papers share a citation group with a training paper.

The shallow full-mode grid uses depths 2 and 3, learning rates 0.003 and 0.01, and equal neural-model tuning budgets. The best checkpoint minimizes validation cross-entropy, configuration selection maximizes validation macro-F1, and final networks are trained using seeds 41, 42 and 43. The test set is for reporting.

### B. Deep residual comparison (4, 10 and 100 node-path layers)

The deep models hold exact duplicate input vectors within a single partition through group-aware 50/25/25 splits. The stored Cooking200 split is 3,702/1,850/1,851; CiteSeer is 1,655/828/829. The split search uses class labels to achieve balance before fitting. Deep experiments are transductive.

The revised 4- and 100-layer runs share width 64, dropout 0.25, AdamW (learning rate 0.001, weight decay 0.0005), 200 epochs at most, patience 25, and seeds 41–43. They select checkpoints by validation loss. Each 100-layer run contains 18 full-structure neural fits and 12 random-ablation fits, plus logistic regression. The four-layer run contains 18 full-structure and 60 ablation fits, plus logistic regression.

### C. Structural ablations

We vary the available hyperedges and train a fresh model for each retained subset. This probes the contribution of propagation rather than merely comparing final scores.

- The shallow Cooking200 **ID ablation** uses dish IDs as features to isolate the structural signal. It compares retained smallest groups, two random orders (711 and 977), and a clique projection. Ingredient vectors are not provided in this experiment.
- The shallow CiteSeer ablation retains the full text matrix and varies co-citation groups (smallest-first and two random orders).
- The deep experiments always reuse the complete original input feature matrix, including at 0% retention. They retrain HNHN with nested random retained sets (seed 711). The four-layer Cooking200 study additionally removes the largest hyperedges first with a 10% deletion step, comparing both strategies on the same split.

## 5. Saved test results

Macro-F1 gives equal weight to all classes. Values below are percentages, with sample standard deviations across initialization seeds where available. Logistic regression has one score per split. These are stored notebook outputs, not fresh reruns.

### Shallow models (small label budget)

| Dataset/setting | Logistic | MLP | GCN | HGNN |
|---|---:|---:|---:|---:|
| Cooking200, full catalog | 31.53 | 29.94 ± 0.35 | 38.64 ± 0.22 | **50.41 ± 0.78** |
| Cooking200, training catalog | **31.53** | 28.92 ± 1.00 | 27.83 ± 0.41 | 31.26 ± 0.58 |
| Cooking200, new split 1701 | **32.82** | 29.80 ± 0.50 | 27.08 ± 0.22 | 32.28 ± 0.55 |
| Cooking200, new split 1801 | **34.61** | 31.98 ± 0.54 | 27.73 ± 0.31 | 34.18 ± 0.29 |
| CiteSeer, full catalog | 57.88 | 55.68 ± 0.13 | 61.04 ± 0.26 | **61.57 ± 0.20** |
| CiteSeer, arriving papers | **57.88** | 55.68 ± 0.13 | 56.51 ± 0.28 | 56.36 ± 0.45 |

Cooking200's HGNN-edgeReLU obtains 50.07 ± 0.45% in the full catalog. The average per-cuisine F1 of HGNN is above GCN for all 20 classes on the official split (see the per-class table in `cooking200.ipynb`). Gains vary widely; cuisine ID 9 has only 36 test dishes and F1 rises from 0.041 to 0.174. The two new-recipe splits confirm that logistic regression remains competitive. For CiteSeer, 1,854 of the 3,312 papers have no original co-citation groups, limiting potential message-passing benefits.

### Deep models (larger label budget)

| Model | Cooking200, 4L | Cooking200, 10L* | Cooking200, 100L | CiteSeer, 100L |
|---|---:|---:|---:|---:|
| Logistic | 62.25 | 62.25 | 62.25 | 44.18 |
| MLP | 62.40 ± 1.98 | 55.71 ± 1.85 | 58.55 ± 1.42 | 64.96 ± 2.63 |
| GCN | 63.01 ± 1.63 | 62.53 ± 0.73 | 62.39 ± 1.56 | 65.70 ± 2.15 |
| HGNN | 62.89 ± 1.34 | 62.03 ± 0.89 | 62.18 ± 1.65 | 65.81 ± 1.77 |
| HGNN-edgeReLU | 63.09 ± 1.23 | 61.65 ± 0.40 | 61.90 ± 1.33 | 65.76 ± 1.45 |
| HNHN | **63.34 ± 1.39** | **63.22 ± 1.19** | 62.19 ± 0.84 | **67.63 ± 0.74** |
| HNHN-linearEdge | 62.86 ± 0.41 | 62.81 ± 1.29 | **62.57 ± 0.56** | 66.57 ± 0.94 |

*The ten-layer run is exploratory and predates the residual scaling and isolated-node bias fix. Do not interpret its differences from revised models as an isolated depth effect. The deep CiteSeer logistic baseline uses fixed `C=1` on L1-normalized text, whereas the shallow baseline is tuned. These scores are not directly comparable across label budgets, splits or training protocols.

On 100-layer Cooking200, HNHN-linearEdge leads the full-structure models in macro-F1, accuracy (76.10%) and log loss (0.8751). Its macro-F1 gap over GCN is only 0.18 points. On 100-layer CiteSeer, HNHN leads macro-F1 and log loss (0.8394); GCN slightly leads accuracy (72.74% vs. 72.70%). These results support a dataset-dependent interpretation of the edge nonlinearity.

### Fixed-feature HNHN ablation

| Hyperedges retained | Cooking200 100L | CiteSeer 100L |
|---:|---:|---:|
| 100% | 62.19 | 67.63 |
| 75% | 61.75 | 66.76 |
| 50% | 60.55 | 66.32 |
| 25% | 61.65 | 66.69 |
| 0% | 63.30 | 66.29 |

Full structure improves log loss over zero retention for both 100-layer tasks (Cooking200: 0.8822 vs 0.9313; CiteSeer: 0.8394 vs 0.8655). For Cooking200 the 0%-retention model has a higher macro-F1 even though its probability predictions are worse by log loss. The empty-edge HNHN architecture retains its input projection, normalized residual path and classifier, so it differs from the MLP baseline.

With four layers on Cooking200, full HNHN obtains 63.34% macro-F1, random removal of 50% of groups 63.35%, largest-first removal of 50% 62.81%, and removal of all groups 62.12%. The full vs. empty log losses are 0.9083 and 0.9367. At 50% removal, random deletion isolates 192 dishes, while largest-first deletion isolates 4,259. Thus the number of removed groups alone is insufficient to describe structural damage.

The original ID-based ablation yields 19.39% macro-F1 with all ingredient groups, 1.46% with only the smallest 25%, and 15.15%/19.43% with two random 25% subsets. These numbers concern a structure-only input representation and should be read separately from ingredient-feature experiments.

## 6. Reproduce the experiments

Install the requirements in a fresh environment and open JupyterLab:

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Alternatively upload a notebook to [Google Colab](https://colab.research.google.com/). Select a GPU runtime for the deep experiments; the main notebooks detect CUDA automatically and have CPU fallbacks. For the historical pilot, run its DHG installation cell first (it pins DHG 0.9.7 with separate dependencies).

1. Choose `MODE = "quick"` for a shallow pipeline check, or `QUICK = True` for a deep smoke test. These shortened runs are for debugging.
2. Set `MODE = "full"` or `QUICK = False` to reproduce the reported experiment, restart the kernel, and run all cells in order. The first run downloads the specified data release. Respect the notebook's data-integrity checks.
3. Keep the final result archive from the last cell. The saved metrics may vary with package versions, hardware and numerical nondeterminism.

The main notebooks export timestamped archives under `cooking200_runs/` or `paper_runs/`, containing metrics, validation search, training details, configurations and hashes, split information, probabilities, and figures. The deep notebooks write timestamped `cooking200_deep_results/` or `citeseer_deep_results/` archives with `metrics.csv`, `history.csv`, `split.npz`, `edge_order.npy` (or strategy-specific edge orders), `labels.npy`, probabilities, figures and `config.json`.

## 7. Interpretation and limitations

- Access to a complete unlabeled catalog can greatly affect model performance. The arriving-item evaluation demonstrates that these results cannot be assumed to transfer to unseen objects.
- With Cooking200, the training-only vocabulary also changes feature availability, so the drop combines a change in features with a change in propagation. The deep ablation fixes all features to isolate the structural intervention more directly.
- The standard HGNN operator is pairwise-equivalent. A gain over the chosen GCN is evidence about the tested weighting and normalization, while nonlinear edge neurons investigate a richer form of processing.
- The deep HNHN variants have more parameters than the corresponding MLP, GCN or HGNN. Three seeds quantify initialization sensitivity on a single split; one random deletion order in deep experiments does not quantify structural sampling uncertainty. Differences of fractions of a percentage point should be interpreted cautiously.
- A richer follow-up would repeat independent group-aware splits and deletion orders, match model parameter budgets, tune the deep logistic baseline with the same validation discipline, and measure how group homogeneity or oversmoothing relate to errors.

## Team contributions

- **Stepan Bondar:** theoretical foundations, mathematical formulation of hypergraph propagation, and dataset selection.
- **Ivan Tarasov:** CiteSeer data preparation, paper-topic classification experiments, and analysis of co-citation structure.
- **Maksim Retinskii:** Cooking200 data preparation, cuisine classification and structural ablation experiments, GitHub repository and project coordination (chat and meetings).
- **All members:** interpretation of results, comparison of findings across datasets, and preparation for the defense.

## References

- [Kipf & Welling, Semi-Supervised Classification with Graph Convolutional Networks (2017)](https://arxiv.org/abs/1609.02907)
- [Feng et al., Hypergraph Neural Networks (2019)](https://arxiv.org/abs/1809.09401)
- [Dong, Sawin & Bengio, HNHN: Hypergraph Networks with Hyperedge Neurons (2020)](https://arxiv.org/abs/2006.12278)
- [DHG-data Cooking200](https://huggingface.co/datasets/iMoonLab/DHG-data/tree/main/datasets/cooking_200) and [CiteSeer co-citation](https://huggingface.co/datasets/iMoonLab/DHG-data/tree/main/datasets/cocitation_citeseer)
