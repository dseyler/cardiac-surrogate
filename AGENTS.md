# Rules for agents working in this repository

This repository will be public. Keep it small, reproducible and free of anything
machine- or person-specific. Read this file before adding or moving anything.

## What this project is

A neural surrogate for cardiac mechanics. It trains PhysicsNeMo's GeoTransolver to predict
deformed heart geometry from a reference mesh plus scalar model parameters, using
finite-element simulations as training data. Training and inference are run with the
**unmodified** PhysicsNeMo crash recipe; this repository adds the data reader, the
experiment configs and the data-preparation code around it.

## Where things go

| Path | Contents |
|---|---|
| `src/cardiac_surrogate/` | Importable library code. `readers/` for datapipe readers, `data/` for dataset preparation, `baselines/` for reference models without a neural network, `models/` for models that plug into the recipe, `evaluation/` for metrics, `conventions.py` for shared names. |
| `conf/` | Hydra configs. Experiment configs at the top level; component configs in the recipe's group folders (`reader/`, `model/`, ...). |
| `scripts/` | Thin command-line entry points that call into `src/`. No logic that needs testing lives here. |
| `scripts/<cluster>/` | Job scripts and environment templates for one cluster (e.g. `sherlock/`). Nothing cluster-specific goes anywhere else. |
| `docs/` | Human documentation. `dataset.md` describes the data; `dataset_spec.md` is the specification given to the data generator. |
| `tests/` | Pytest tests. `synthetic.py` builds the tiny fake dataset they run on. |
| `external/` | Git-ignored third-party checkouts created by `scripts/setup_external.sh`. |

If something does not fit this table, propose a place for it before creating a new
top-level folder.

## Hard rules

1. **Never commit data or results.** No meshes (`.vtp`, `.vtu`), datasets, checkpoints,
   logs, figures generated from real runs, or container images. They live outside the
   repository and are located through environment variables.
2. **No machine- or person-specific values.** No absolute paths, usernames, allocation or
   project IDs, hostnames of private machines, e-mail addresses, tokens or keys. Paths come
   from `CARDIAC_DATA_ROOT`, `CARDIAC_RUNS_DIR` and the other variables in
   `scripts/sherlock/env.example.sh`. Real values go in the git-ignored `env.sh`.
3. **Do not edit `external/`.** Change behavior by adding a reader or a config. If the
   recipe truly must change, stop and ask; do not patch it in place.
4. **The PhysicsNeMo version is pinned** in `scripts/setup_external.sh` and must match the
   version installed by `scripts/sherlock/setup_venv.sh`. Change both together,
   deliberately, and say so in the commit message.
5. **Do not commit, push, or create a remote unless asked.**
6. **No subject information beyond the study IDs already in use** (e.g. `TR-1311`).

## Experiments are configs, not code

- One file per experiment in `conf/`, named `<subject>_<mesh>_<input>_to_<target>.yaml`
  (for example `tr1311_surface_rr80_to_rr40.yaml`). `experiment_name` equals the file name.
  The plain name is the GeoTransolver experiment; the same experiment with another model
  adds a suffix (`..._mlp.yaml`) and changes nothing but the model. `tr3` in place of a
  subject means the three subjects TR-1311, TR-1321 and TR-1322 together; those configs
  read `CARDIAC_DATA_ROOT_TR3`. `holdoutNNNN` (for example `holdout1322`) means the same
  dataset with TR-NNNN left out of training and used for validation, through
  `reader.subjects`; the sample counts under `training` must match that selection.
  `_plus` is GeoTransolver with Transolver++ slicing (`model.plus: true`) and changes
  nothing else.
  `_normals` gives every node its outward unit surface normal as an input next to its
  coordinates (the `normal` point array, written into a dataset by
  `scripts/add_normals.py`; `datapipe.static_features: [normal]`) and changes nothing
  else. With pose augmentation it also sets `model.rotate_vector_features: true`, so
  the normals turn with the heart.
  `_mgn` is MeshGraphNet (the recipe's `mgn_one_shot`). Besides the model it sets the
  graph datapipe (`datapipe: graph`, which the model requires) and
  `reader.graph_edges: triangles_and_wall`, the graph it runs on; it changes nothing
  else. Its configs run in the second environment with PyTorch Geometric
  (`scripts/sherlock/setup_venv.sh --gnn`; jobs with `CARDIAC_VENV=$CARDIAC_GNN_VENV`).
  Three suffixes change the training only, not the test: `_poseaug` trains with a random
  rigid pose in every step (a model class; rotation up to 15 degrees), `_fullrot` does
  the same with any orientation, and `_resample` trains on runs whose points
  were redrawn on the surface (`CARDIAC_DATA_ROOT_TR3_RESAMPLED`, written by
  `scripts/resample_dataset.py`). Validation and inference read the original nodes.
  `_finetune1322_nNN` continues training from the final weights of the config it
  extends on the first NN training runs of TR-1322 (copy the weights first with
  `scripts/start_from_checkpoint.sh`; the config keeps that run's normalisation
  through `cardiac_surrogate.datapipes.frozen_stats`). `_replay` adds NN runs of each
  subject the starting weights were trained on. `tr1322_..._nNN` trains on the
  same NN runs from scratch.
- Start each config with a comment stating input, output and model.
- **Never edit a config that has produced reported results.** Copy it under a new name.
- Keep the linked values consistent, and keep the comments that say so:
  `training.num_time_steps == len(reader.frames)`,
  `model.out_dim == (num_time_steps - 1) * 3` (plus widths of `dynamic_targets`),
  `model.global_dim == len(datapipe.global_features)`,
  `model.functional_dim == 3 + total width of datapipe.static_features`.
- Every array under `datapipe.static_features` must also be listed in `reader.static_fields`.

## Data conventions

These are defined once in `src/cardiac_surrogate/conventions.py` and described in
`docs/dataset.md`. Use the helpers; do not re-type the patterns.

- Runs are `run_000` ... `run_127`, numbered by Sobol index. A file's stem is its run ID,
  and failed runs are never renumbered.
- Per-frame arrays are `<field>_tKKK`, where `KKK` is the **original** saved-frame index
  (000-079), also in extracted datasets. Frame 000 is RR80; frame 048 is RR40.
- Positions at a frame are `points + displacement_tKKK`. Mesh points are the RR80 geometry.
- Units: mm, s, Pa, mL. Model parameters are fed to the network scaled to [0, 1]
  (`global_features.json`); raw values are in `parameters_raw.json`.
- The train / validation / test split is the one in the dataset's `splits.json`. Do not
  re-split, and never use test runs for training, tuning or normalization statistics.
- In a dataset with several subjects, run IDs are `<subject>_run_XXX` (subject in
  lowercase letters and digits, e.g. `tr1311`); use `qualified_run_id` and `subject_of`
  from `conventions.py`, never string handling of your own. Hearts are stored centred and
  rotated to a common pose; the manifest holds each subject's transform.
- Every derived dataset carries a `manifest.json` recording its source, frames, fields and
  the code commit that produced it.

## Code

- Python 3.10+, formatted and linted with `ruff` (settings in `pyproject.toml`).
- Library code must import without PhysicsNeMo or PyTorch installed, so tests run on a
  laptop. Code that needs them belongs in the recipe, behind a lazy import, or in
  `models/` or `datapipes/`, which nothing else imports. The same holds for scikit-learn in `baselines/`.
- Every model is scored by `scripts/evaluate.py`, on the test split, from predictions in
  the layout the recipe's inference writes. Do not add a second way of computing errors.
  Predictions for another split go to `predicted_vtps_<split>/` (`prediction_subdir` in
  `conventions.py`) and are scored with `--split`; report them only for runs the model
  did not train on.
- Fail loudly with a message that names the file and what was expected. Do not fall back
  silently when data is missing.
- New readers and data-preparation code need tests that run on the synthetic dataset.
  Run `python -m pytest` before finishing; it takes a few seconds.

## Documentation

- Update `docs/dataset.md` when the dataset, its conventions or the extraction change.
- Update `README.md` when the layout or the commands change.
- State what was verified and what was not. Do not describe a run as successful unless it
  was run.
- Report results with the config name and the git commit they came from.
