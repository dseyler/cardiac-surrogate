# Baselines

Simple models to compare GeoTransolver against, scored on the same test runs with the
same script. They answer two questions: does a model use the parameters at all, and does
the neural network do better than a classical surrogate?

Every run in the current dataset shares one mesh (same nodes, same order) and one input
geometry. A run's answer is therefore a single displacement field, and only the five
parameters differ between runs. The first three baselines rely on this and will refuse a
dataset where the meshes differ.

| Baseline | Run folder suffix | What it predicts | Needs |
|---|---|---|---|
| No motion | `_no_motion` | The input geometry, unchanged | nothing |
| Mean displacement | `_mean` | The average training displacement, the same for every run | training runs |
| PCA + Gaussian process | `_pca_gp` | Displacement as a combination of the main modes of the training fields; a Gaussian process per mode maps the parameters to its weight | scikit-learn, CPU |
| Per-node MLP | `_mlp` | One small network applied to each node separately: position and parameters in, displacement out | PhysicsNeMo, GPU |

Reading the comparison:

- A model that does not beat **mean displacement** is ignoring the parameters.
- **PCA + Gaussian process** is the standard surrogate for this kind of problem (fixed mesh,
  few parameters, smooth response) and is the one to beat. It cannot be used across
  subjects, whose meshes differ.
- The **per-node MLP** gets the same inputs as GeoTransolver but no exchange of
  information between nodes, so the gap between the two is what the attention adds.

## Classical baselines

```bash
python scripts/run_classical_baselines.py --target-frame 48
```

This reads `$CARDIAC_DATA_ROOT`, fits on the training runs and writes predictions for the
test runs to `$CARDIAC_RUNS_DIR/tr1311_surface_rr80_to_rr40_{no_motion,mean,pca_gp}/`. It
takes minutes on a CPU. On Sherlock, run it through `scripts/sherlock/in_env.sh`.

The number of PCA components is chosen from 5, 10, 20 and 40 by error on the validation
runs. The choice, the variance it explains and the validation error of each candidate are
recorded in `fit.json` in the run folder. The Gaussian processes use an RBF kernel with
one length scale per parameter plus a noise term, on the parameters as scaled in
`global_features.json`.

## Per-node MLP

The model is `cardiac_surrogate.models.pointwise_mlp.PointwiseMLPOneShot`, a thin wrapper
around PhysicsNeMo's `FullyConnected` (6 hidden layers of 256, skip connections, about
0.33 million weights; GeoTransolver has 7.1 million). It is trained and run by the same
recipe as GeoTransolver, with a config that differs only in the model:

```bash
scripts/run_recipe.sh train     tr1311_surface_rr80_to_rr40_mlp
scripts/run_recipe.sh inference tr1311_surface_rr80_to_rr40_mlp
```

> The MLP has not been trained yet. Its unit test (`tests/test_pointwise_mlp.py`) needs
> PhysicsNeMo and is skipped elsewhere.

## Evaluation

```bash
python scripts/evaluate.py --target-frame 48 $CARDIAC_RUNS_DIR/tr1311_surface_rr80_to_rr40*
```

For every run folder given, this compares each predicted mesh with the simulation
(`points + displacement_t048` in the dataset), prints one table and writes
`metrics.json` with per-run numbers into the folder. All values are distances between a
predicted and a simulated node position, in mm:

- **mean**: averaged over nodes, then over test runs.
- **worst run**: the highest per-run mean, with that run's ID.
- **max node**: the largest error at any single node in any run.

The table is given for all nodes and, separately, for heart tissue and for the slab
(`region == 2`). Nothing is excluded from training; the split only shows where the error is.
