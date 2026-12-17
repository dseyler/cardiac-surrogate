# cardiac-surrogate

A neural surrogate for cardiac mechanics. Given a heart surface mesh at one point of the
cardiac cycle and a few constitutive-model parameters, it predicts the deformed geometry
at a later point, in a single network evaluation instead of a finite-element simulation.

The model is [GeoTransolver](https://github.com/NVIDIA/physicsnemo) from NVIDIA PhysicsNeMo,
trained with PhysicsNeMo's crash-dynamics recipe used unmodified. This repository provides
what that recipe needs for cardiac data: a reader, experiment configs, and the code that
prepares a compact training set from the simulation output.

Simpler reference models (no motion, mean motion, PCA + Gaussian process, a per-node MLP)
are included for comparison, with one evaluation script for all of them; see
[docs/baselines.md](docs/baselines.md).

**Status:** the pipeline runs end to end on a GPU cluster (training and inference were
smoke-tested for two epochs). No results from a full training run are reported yet.

## Experiments

Single subject:

| | |
|---|---|
| Config | `conf/tr1311_surface_rr80_to_rr40.yaml` |
| Input | Biventricular surface mesh at RR80 (34,798 nodes) and 5 parameters: `tau_max`, `param_a`, `param_a4f`, `b`, `b4f` |
| Output | Node positions at RR40 |
| Data | 112 simulations of one subject: 88 train, 10 validation, 14 test |

Three subjects in one model:

| | |
|---|---|
| Config | `conf/tr3_surface_rr80_to_rr40.yaml` (also `_selfattn`, `_mlp` and `_mlp_local` variants) |
| Input | RR80 surface mesh of TR-1311, TR-1321 or TR-1322 (31,334 to 34,798 nodes), centred and rotated to a common pose by shape, and the same 5 parameters |
| Output | Node positions at RR40 |
| Data | 345 simulations: 276 train, 27 validation, 42 test (the same held-out parameter sets in every subject) |

Leaving one subject out, to test a heart the model has not seen: the same dataset and
four models, trained on two subjects with the third used for validation; for TR-1322
held out, more configs change the training only: random rotations and shifts
(`_poseaug`: up to 15 degrees, GeoTransolver with and without cross-attention;
`_fullrot`: any orientation, all four models), points redrawn on each surface
(`_resample`), and both (`_fullrot_resample`); the surface normal as an extra node
input (`_normals`, `_normals_fullrot`, all three folds); a graph network,
MeshGraphNet (`_mgn`, all three folds); and a series that asks how many
simulations of the new heart are needed, by fine-tuning on 5 to 80 of its runs
(`_finetune1322_nNN`) against training on the same runs from scratch (`conf/tr1322_*_nNN`)
(`conf/holdout1311_*`, `conf/holdout1321_*`, `conf/holdout1322_*`; see
[docs/baselines.md](docs/baselines.md#leaving-one-subject-out)).

See [docs/dataset.md](docs/dataset.md) for the dataset.

## Layout

```
src/cardiac_surrogate/   library: readers/, data/ (extraction), baselines/, models/,
                         evaluation/, conventions.py
conf/                    experiment configs, layered over the recipe's own conf/
scripts/                 command-line entry points; scripts/sherlock/ for that cluster
docs/                    dataset description and specification, baselines, cluster guide
tests/                   unit tests on a synthetic dataset
external/                pinned PhysicsNeMo checkout (git-ignored, created by setup)
```

## Quick start

```bash
# 1. Fetch the pinned PhysicsNeMo recipe (v2.2.0) into external/
scripts/setup_external.sh

# 2. Build the compact training set from the full simulation output
python scripts/extract_compact_dataset.py --source <full dataset> --output <compact dataset>

# 3. Train and run inference, inside an environment with PhysicsNeMo 2.2.0 and a GPU
export CARDIAC_DATA_ROOT=<compact dataset>
export CARDIAC_RUNS_DIR=<folder for run outputs>
scripts/run_recipe.sh train     tr1311_surface_rr80_to_rr40
scripts/run_recipe.sh inference tr1311_surface_rr80_to_rr40

# 4. Fit the baselines and compare everything on the test runs, in mm
python scripts/run_classical_baselines.py --target-frame 48
python scripts/evaluate.py --target-frame 48 $CARDIAC_RUNS_DIR/tr1311_surface_rr80_to_rr40*
```

Each run writes its normalization statistics, checkpoints, TensorBoard logs and predicted
meshes to `$CARDIAC_RUNS_DIR/<config name>/`. Hydra overrides can be appended, for example
`training.epochs=2` for a smoke test.

[docs/running_on_sherlock.md](docs/running_on_sherlock.md) has the full procedure for the
Stanford Sherlock cluster, in a Python environment with PhysicsNeMo installed.

## Development

```bash
pip install -e ".[dev]"
python -m pytest        # runs without PhysicsNeMo, PyTorch or a GPU (the MLP test is skipped)
ruff check .
```

Contributors and coding agents: read [AGENTS.md](AGENTS.md) first.

## Acknowledgements

Built on [NVIDIA PhysicsNeMo](https://github.com/NVIDIA/physicsnemo) (Apache-2.0). The
simulations were run with svMultiPhysics and svZeroDSolver.
