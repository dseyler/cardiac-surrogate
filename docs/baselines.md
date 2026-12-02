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
| Per-node MLP with local geometry | `_mlp_local` | The per-node MLP plus GeoTransolver's ball-query features: each node also sees the positions of its neighbours within about 5 mm, but nothing further away | PhysicsNeMo, GPU |
| GeoTransolver, self-attention only | `_selfattn` | GeoTransolver with cross-attention removed; see the ablation section | PhysicsNeMo, GPU |

Reading the comparison:

- A model that does not beat **mean displacement** is ignoring the parameters.
- **PCA + Gaussian process** is the standard surrogate for this kind of problem (fixed mesh,
  few parameters, smooth response) and is the one to beat. It cannot be used across
  subjects, whose meshes differ.
- The **per-node MLP** gets the same inputs as GeoTransolver but no exchange of
  information between nodes, so the gap between the two is what the attention adds.

## Several subjects

In a dataset with several subjects the first three baselines are fitted once per
subject, since each needs identical nodes; the script does this automatically and writes
all predictions into one run folder per baseline. The per-node MLP and GeoTransolver
train on all subjects together. `evaluate.py` then adds a table of mean error by subject.

The per-node MLP sees only a node's position and the parameters. Where the aligned hearts
overlap it cannot tell which heart a node belongs to, so its error there is a measure of
how much the answer depends on the rest of the shape.

The networks have one config each: `tr3_surface_rr80_to_rr40` (GeoTransolver),
`tr3_surface_rr80_to_rr40_selfattn` (GeoTransolver without cross-attention, see the
ablation section), `tr3_surface_rr80_to_rr40_mlp` and `tr3_surface_rr80_to_rr40_mlp_local`.

The per-node MLP with local geometry
(`cardiac_surrogate.models.pointwise_mlp_local.PointwiseMLPLocalOneShot`) gives the MLP
the ball-query features GeoTransolver computes, with GeoTransolver's settings: for radii
0.05 and 0.25 in normalised coordinates (about 1 mm and 5 mm here), up to 8 and 32
neighbouring positions go through a small network (PhysicsNeMo's
`GeometricFeatureProcessor`) that is trained with the MLP. It is not told which heart a
node belongs to. The three networks then separate two ingredients:

- **MLP → MLP with local geometry:** what knowing the shape of a node's neighbourhood adds.
- **MLP with local geometry → GeoTransolver:** what exchanging information across the
  whole heart adds on top.

```bash
python scripts/run_classical_baselines.py --data-root $CARDIAC_DATA_ROOT_TR3 \
    --target-frame 48 --prefix tr3_surface_rr80_to_rr40
python scripts/evaluate.py --data-root $CARDIAC_DATA_ROOT_TR3 --target-frame 48 \
    $CARDIAC_RUNS_DIR/tr3_surface_rr80_to_rr40*
```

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

## GeoTransolver without cross-attention (ablation)

Each GeoTransolver layer mixes two things: self-attention between its slices, and
cross-attention to a context built from the geometry and the global parameters. The
model `cardiac_surrogate.models.geotransolver_self_attention.GeoTransolverSelfAttentionOneShot`
withholds the context, so every layer uses self-attention only.

```bash
scripts/run_recipe.sh train     tr1311_surface_rr80_to_rr40_selfattn
scripts/run_recipe.sh inference tr1311_surface_rr80_to_rr40_selfattn
```

What to keep in mind when reading the comparison:

- **Two linked changes, not one.** In the standard model the parameters reach the network
  only through the cross-attention context. Without it they are appended to each node's
  input instead (as in the per-node MLP). Removing cross-attention alone would leave the
  model unable to see the parameters.
- **Same size.** The standard model trains 7,110,409 weights; the ablation trains
  6,985,363 (98.2%). Its cross-attention weights and context tokenizers (104,942 weights)
  still exist but receive no gradient, so the count printed at start-up (7,090,305)
  includes them.
- **Geometry context is dropped too**, which carries no information while every run has
  the same geometry. The multi-scale local features are kept.

The learned mixing gate is not a substitute for this ablation. Each layer has one scalar
weight `w` (output = `w` × self-attention + (1 − `w`) × cross-attention), starting at 0.5.
In the 2000-epoch GeoTransolver run it had moved only to 0.46-0.49 by epoch 800 and was
flattening. The layers around the gate can rescale either branch, so its value does not
measure how much each branch matters.

> The ablation has not been trained yet. Its unit test
> (`tests/test_geotransolver_self_attention.py`) needs PhysicsNeMo and is skipped elsewhere.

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
