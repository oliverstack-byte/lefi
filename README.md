# LeFI-WM

## Setup

From the repository root, create a Python 3.12 environment and install the training dependencies. The default run uses one NVIDIA GPU with bfloat16 support.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Train

Set `LOCAL_DATASET_DIR` to the cache root containing a `datasets/` directory. Each preset expects a Stable Worldmodel Lance trajectory dataset at the path below. The corresponding YAML lists the required observation and action columns.

| Dataset preset | Path under `datasets/` |
| --- | --- |
| `pusht` | `pusht_expert_train.lance` |
| `tworoom` | `tworoom.lance` |
| `dmc` (Reacher) | `reacher.lance` |
| `ogb` (Cube) | `ogbench/cube_single_expert.lance` |
| `stochastic_state` | `stochastic_states_dataset.lance` |

```sh
export LOCAL_DATASET_DIR=/path/to/cache
lefi-train data=pusht
```

To train with a table stored elsewhere, pass its absolute path with `data.dataset.name=/path/to/table.lance`. The default configuration uses a three-step history, frame skip 5, batch size 128, and 10 epochs. Hydra accepts overrides such as `seed=90` and `loader.batch_size=32`. For a smoke test, schedule at least two optimizer steps so that the warmup and cosine schedule has a step after warmup.

Each run saves its resolved configuration, CSV metrics and Lightning checkpoints in `outputs/<date>/<time>/`. To resume, use the same dataset and model settings and pass `resume_from=/absolute/path/to/checkpoints/last.ckpt`.

## Implementation

- [Model](src/lefi/models/jepa.py) encodes observations and actions and computes the posterior-conditioned and open-loop prediction losses and the two KL terms.
- [Network components](src/lefi/models/latent_heads.py) implement the action-conditioned context network, categorical posterior and prior, and straight-through code sampling.
- [Training entry point](src/lefi/train.py) assembles the data pipeline, adds the SIGReg penalty and runs optimization. [Training configurations](src/lefi/configs/) specify the architecture, loss weights and dataset settings.
