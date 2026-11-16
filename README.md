# Leak-CURBER

[![NeurIPS 2026 paper on OpenReview](https://img.shields.io/badge/NeurIPS%202026-OpenReview-1F6FEB)](https://openreview.net/forum?id=Tn4JHggWJI)
[![Project page](https://img.shields.io/badge/Project-page-1F6FEB)](https://bisect-group.github.io/Leak-CURBER/)
[![Hugging Face datasets](https://img.shields.io/badge/Hugging%20Face-datasets-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/collections/bisectgroup/leak-curber)
[![Leaderboard Space](https://img.shields.io/badge/Leaderboard-Space-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/bisectgroup/Leak-CURBER-leaderboard)
[![DOI](https://img.shields.io/badge/DOI-10.7910%2FDVN%2FCZW47K-5B7C99)](https://doi.org/10.7910/DVN/CZW47K)
[![Tests](https://github.com/bisect-group/Leak-CURBER/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/bisect-group/Leak-CURBER/actions/workflows/test.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-5B7C99?logo=python&logoColor=white)](environment.yaml)
[![Code license MIT](https://img.shields.io/badge/Code-MIT-5B7C99)](LICENSE)
[![Data license CC BY-NC-SA 4.0](https://img.shields.io/badge/Data-CC%20BY--NC--SA%204.0-5B7C99)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Stars](https://img.shields.io/github/stars/bisect-group/Leak-CURBER?style=flat)](https://github.com/bisect-group/Leak-CURBER/stargazers)
[![Unique clones](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fbisect-group%2FLeak-CURBER%2Ftraffic%2Fclones.json)](https://github.com/bisect-group/Leak-CURBER/graphs/traffic)

Leak-CURBER measures how well models generalize to unfamiliar enzymes, molecules and reactions. It combines data from 10 biochemical databases and covers 10 prediction tasks. Its evaluation splits control overlap between training and test data by protein sequence, protein structure, molecular structure, reaction similarity or annotation date. [NeurIPS 2026 paper](https://neurips.cc/virtual/2026/loc/sydney/poster/139384)

**You can train on the public data and get a test score through the leaderboard.** The release includes training and validation rows, baseline inputs, precomputed embeddings, and code for training models and generating splits. The leaderboard keeps its test rows hidden. A full local rerun of the paper requires the original split folders, which contain those rows.

## Inspect a sample

Each sample contains up to 64 rows and keeps the columns from the released file. The example below uses pandas to show the columns and first row of the kcat sample. It requires Python, pandas and `pyarrow`. [Sample data guide](sample_data/README.md)

```bash
git clone https://github.com/bisect-group/Leak-CURBER.git
cd Leak-CURBER
python - <<'PY'
import pandas as pd

sample = pd.read_parquet("sample_data/Leak-CURBER-kcat/data/train.parquet")
print(sample.columns.tolist())
print(sample.head(1).to_string(index=False))
PY
```

## Choose a task

| Task family            | Prediction tasks                                            | Paper result tables                                                                                         |
| ---------------------- | ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Reaction outcome       | Predict products from reactants or reactants from products. | [Forward synthesis](figures/data/forward_synthesis.csv) · [Retrosynthesis](figures/data/retrosynthesis.csv) |
| Enzyme function        | Assign an EC class or retrieve an enzyme for a reaction.    | [EC classification](figures/data/ec_classification.csv) · [Enzyme retrieval](figures/data/retrieval.csv)    |
| Enzyme kinetics        | Predict a kinetic parameter for an enzyme.                  | [kcat](figures/data/kcat.csv) · [Km](figures/data/km.csv) · [Ki](figures/data/ki.csv)                       |
| Protein–ligand binding | Predict a binding or activity measurement.                  | [Kd](figures/data/kd.csv) · [EC50](figures/data/ec50.csv) · [IC50](figures/data/ic50.csv)                   |

## Get the data

| Resource                                                                                     | What it contains                                                                                                                                                                           |
| -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [Harvard Dataverse, version 3.0](https://doi.org/10.7910/DVN/CZW47K)                         | Leaderboard training and validation rows under `leaderboard_train_val/`. The release also includes molecular conformers, protein structures, reaction atom maps, and baseline checkpoints. |
| [Hugging Face collection](https://huggingface.co/collections/bisectgroup/leak-curber)        | Task datasets and leaderboards. The datasets contain the same public rows as Dataverse, with training and validation rows combined.                                                        |
| [Precomputed embeddings](https://huggingface.co/datasets/bisectgroup/Leak-CURBER-embeddings) | Embeddings for use as model inputs.                                                                                                                                                        |

## Evaluate a model

Train only on the released training and validation rows. Open the leaderboard for your task and follow its submission instructions. Each board evaluates the model on the hardest leakage-controlled split for that task. A score of **0** matches the task’s naive reference. A score of **1** is perfect. See the paper appendix for the scoring method. [Leaderboards](https://huggingface.co/collections/bisectgroup/leak-curber) · [Paper](https://neurips.cc/virtual/2026/loc/sydney/poster/139384)

## Run a baseline

Choose a baseline for your task. The baseline guide lists each model, its supported tasks, its environment and its required inputs. [Baseline guide](docs/reproducing_baselines.md)

From the repository root, fetch the baseline submodules and create the Conda environment.

```bash
git submodule update --init --recursive
bash scripts/setup_env.sh
conda activate leakcurber
```

The setup script installs the repository and writes its path to `.env`. If your baseline needs MMseqs2, Foldseek, BLAST or DIAMOND, add `--tools` to the setup command.

**Example: KcatNet for kcat prediction**

Run this command to see the input paths and commands that KcatNet uses.

```bash
baselines/KcatNet/emulator_bench/run.sh --dry-run
```

The dry run only prints the commands. Training and evaluating KcatNet on the paper splits requires the full kcat split folders. For another baseline, use the command listed for that model in the [baseline guide](docs/reproducing_baselines.md).

## Generate splits

To list the split families available in your installation, run the following command from the repository root.

```bash
python scripts/generate_splits.py --list-splits
```

To generate a split for your own data, configure the input paths and choose a split family. The split guide describes the required columns, thresholds, external tools and output files for each family. [Split guide](docs/splits/overview.md)

For details on how we built the benchmark, see the source and dataset notes. They document the construction process. We withhold the dataset builders and full datasets because the builders and splitters together could recreate the hidden test rows. [Source database notes](docs/sources/) · [Dataset construction notes](docs/datasets/)

## Citation

If you use Leak-CURBER, please cite the paper. GitHub’s **Cite this repository** button provides the citation. [Citation metadata](CITATION.cff)

## License

| Material            | License                                                                                                    |
| ------------------- | ---------------------------------------------------------------------------------------------------------- |
| Repository code     | [MIT](LICENSE)                                                                                             |
| Released data       | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)                                      |
| Baseline submodules | Each baseline retains its upstream license. See the corresponding directory under [baselines](baselines/). |
