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

## Leaving one subject out

The experiments above test parameter sets a model has not seen, on hearts it was trained
on. The `holdout` configs test a heart it has not seen: each subject is left out in turn
and the four networks are trained on the other two.

| Config prefix | Trained on | Held out | Training runs |
|---|---|---|---|
| `holdout1311_surface_rr80_to_rr40` | TR-1321, TR-1322 | TR-1311 | 187 |
| `holdout1321_surface_rr80_to_rr40` | TR-1311, TR-1322 | TR-1321 | 181 |
| `holdout1322_surface_rr80_to_rr40` | TR-1311, TR-1321 | TR-1322 | 184 |

Each prefix has the four network configs (no suffix, `_selfattn`, `_mlp`, `_mlp_local`).
They read the three-subject dataset and differ from the `tr3` configs only in
`reader.subjects`, the sample counts and the number of epochs (1000).

- **Training** reads the training runs of the two training subjects. The normalisation
  statistics come from these runs only.
- **Validation** reads the 9 validation runs of the held-out subject, so the validation
  error logged during training is the error on an unseen heart. Nothing is tuned on it
  and the last checkpoint is the one evaluated.
- **Inference** predicts the test runs of all three subjects: the same 14 parameter sets
  in each. In the by-subject table of `evaluate.py`, the held-out subject's column is the
  unseen-heart error and the other two columns are the usual held-out-parameter error.

```bash
scripts/run_recipe.sh train     holdout1322_surface_rr80_to_rr40
scripts/run_recipe.sh inference holdout1322_surface_rr80_to_rr40
python scripts/evaluate.py --data-root $CARDIAC_DATA_ROOT_TR3 --target-frame 48 \
    $CARDIAC_RUNS_DIR/holdout1322_surface_rr80_to_rr40* $CARDIAC_RUNS_DIR/tr3_surface_rr80_to_rr40*
```

A model trained this way has seen none of the held-out subject's runs, so all of them
can be scored, not only its test runs. Its training-split runs use parameter sets the
model met on the other two hearts; its validation and test runs use parameter sets it
never met. Predicting the other splits takes two overrides per split (the Sherlock job
script does it with `--splits train,validation,test`):

```bash
scripts/run_recipe.sh inference holdout1322_surface_rr80_to_rr40 \
    'inference.raw_data_dir_test=${training.raw_data_dir}' \
    inference.output_dir_pred=./predicted_vtps_train inference.output_dir_exact=./exact_vtps_train
python scripts/evaluate.py --data-root $CARDIAC_DATA_ROOT_TR3 --target-frame 48 --split train \
    $CARDIAC_RUNS_DIR/holdout1322_surface_rr80_to_rr40*
```

`evaluate.py --split train` reads `predicted_vtps_train/` and writes `metrics_train.json`,
so these numbers stay apart from the test results. In that table only the held-out
subject's column is a test of the model; the other two columns are its training error.

Reading the comparison:

- The same test runs scored by a `tr3` model show what having seen the heart is worth.
- For the held-out subject, the gap between its training-split runs (new heart, known
  parameters) and its validation and test runs (new heart, new parameters) shows how
  much of the error comes from the parameters and how much from the shape.
- No motion is the only classical baseline that needs no data from the held-out
  subject; mean displacement and PCA + Gaussian process are fitted on that subject's own
  training runs, so they count as having seen the heart.
- Three held-out subjects are three data points. The runs within a subject are not
  independent evidence about new hearts.

The heart is placed in the common pose from its RR80 shape alone, which can be done for
any new heart, so the alignment gives the model nothing about the held-out motion.

> These configs have not been trained yet.

### Training with random poses

The networks learn the motion at absolute positions, so a heart that is slightly rotated
or shifted is predicted worse. `holdout1322_surface_rr80_to_rr40_poseaug` trains
GeoTransolver with a random rigid pose in every step
(`cardiac_surrogate.models.geotransolver_pose_augmented.GeoTransolverPoseAugmentedOneShot`):
the input heart is rotated by up to `max_rotation_deg` (15 degrees) about a random axis
through the dataset origin and shifted by up to `max_shift` (5 mm) along each axis, the
network predicts in that pose, and the prediction is moved back before the loss. Rigid
motion does not change the mechanics, so the moved simulation is the exact answer and no
new simulations are needed. Validation and inference use the model without augmentation.
Everything else equals `holdout1322_surface_rr80_to_rr40`.

`holdout1322_surface_rr80_to_rr40_selfattn_poseaug` does the same for GeoTransolver without
cross-attention (`GeoTransolverSelfAttentionPoseAugmentedOneShot` in the same module);
everything else equals `holdout1322_surface_rr80_to_rr40_selfattn`.

The `_fullrot` configs (one for each of the four networks) use any orientation instead
of a rotation of up to 15 degrees: `max_rotation_deg: 180` draws the rotation evenly from
all rotations, and the shift stays at 5 mm. The two per-node MLPs get the same
augmentation from `cardiac_surrogate.models.pointwise_mlp_pose_augmented`. The plain MLP
sees one node at a time and cannot tell which way a heart is turned, so its `_fullrot`
run is a control with no exact answer, not a candidate model.

For the other two folds (`holdout1311`, `holdout1321`) there are `_fullrot` configs for
GeoTransolver with and without cross-attention only.

### Surface normals as node inputs

The `_normals` configs (GeoTransolver, all three folds) give each node its outward unit
surface normal next to its coordinates, so the node embedding reads six numbers instead of
three. The ball-query features and the context still use coordinates only. Everything else
equals the config without the suffix. `_normals_fullrot` does the same for the `_fullrot`
configs; there the pose augmentation turns the normals with the heart
(`model.rotate_vector_features: true`). The dataset needs the `normal` array first:

```bash
python scripts/add_normals.py $CARDIAC_DATA_ROOT_TR3
sbatch scripts/sherlock/train.sbatch holdout1322_surface_rr80_to_rr40_normals
```

These models are scored on the standard test set only: the rotated and resampled test
sets do not carry normals.

### A graph network: MeshGraphNet

The `_mgn` configs (all three folds) train PhysicsNeMo's MeshGraphNet, the standard
graph network for mesh simulations, as a benchmark for GeoTransolver. It is the crash
recipe's own one-shot model (`rollout.MeshGraphNetOneShot`), at its default size: 15
message-passing layers of width 128, about 2 million weights (GeoTransolver: 7.1
million). Like the other networks it trains on two hearts and is scored on all three;
one model serves every heart, because its weights are shared over nodes and edges and
it reads each edge as a relative vector.

- **Node input:** the coordinates and the 5 parameters, copied to every node.
- **Edge input:** the edge vector and its length on the input surface, standardized
  with the training runs' statistics (`stats/edge_stats.json`).
- **Output:** the node displacement, added to the input position, as in the other
  networks. Everything else (runs, epochs, optimizer, learning rate, mixed precision,
  loss) equals the GeoTransolver config without the suffix.

**The graph.** The surface is three closed meshes that share no node: the epicardium
with the base, the LV endocardium and the RV endocardium. On the triangle edges alone
no message could cross the wall. The reader option `graph_edges: triangles_and_wall`
(`cardiac_surrogate.data.graph_edges`) adds one edge per node through the wall: a ray
from the node into the tissue, against the outward normal, meets the surface on the
other side, and the node is linked to the nearest corner of the triangle it hits. A
ray into the tissue leaves it at the first surface it crosses, so no edge crosses a
cavity. On the three hearts:

| | TR-1311 | TR-1321 | TR-1322 |
|---|---|---|---|
| Nodes | 34,798 | 34,027 | 31,334 |
| Triangle edges | 104,376 | 102,063 | 93,984 |
| All edges (after merging duplicates) | 131,814 | 128,462 | 119,350 |
| Rays that hit within 30 mm | 98.6% | 99.2% | 99.1% |
| Wall thickness along the ray, median (95th percentile) | 5.4 (10.7) mm | 4.8 (10.2) mm | 5.4 (10.6) mm |
| Connected pieces: triangles only → all edges | 3 → 1 | 3 → 1 | 3 → 1 |

The edges are built from the input surface when the files are read, once per heart, and
are not stored in the dataset. The mesh edges are about 1.2 mm long, so 15 layers carry
a message about 18 mm along the surface; the parameters reach every node directly.

**Environment.** PhysicsNeMo's graph layers need PyTorch Geometric and `torch_scatter`.
There is no `torch_scatter` build for the main environment's PyTorch (2.13), and NVIDIA's
PhysicsNeMo container needs a newer GPU driver than Sherlock's. The `_mgn` configs
therefore run in a second environment, the same except for PyTorch 2.12 and the two
graph packages (`setup_venv.sh --gnn`, see
[running_on_sherlock.md](running_on_sherlock.md)):

```bash
CARDIAC_VENV=$CARDIAC_GNN_VENV \
    sbatch scripts/sherlock/train.sbatch holdout1322_surface_rr80_to_rr40_mgn
CARDIAC_VENV=$CARDIAC_GNN_VENV \
    sbatch scripts/sherlock/inference.sbatch holdout1322_surface_rr80_to_rr40_mgn
```

`scripts/evaluate.py` scores the predictions as for any other model.

**Other point densities.** The resampled test sets (`p010` to `p400`, see below) are point
clouds without triangles. For them the reader builds the graph from the points
(`reader.graph_edges=knn_and_wall`, `cardiac_surrogate.data.graph_edges.cloud_graph_edges`):
each point is linked to its 6 nearest points on the same closed surface, and through the
wall to the point nearest to where its ray, cast against the run's original surface
(`reader.graph_surface_dir`), leaves the tissue. On the original nodes this graph holds
98.8% of the triangle edges, with mean degree 7.8 against 7.6. On a cloud of another
density the edges are shorter or longer than any the model was trained on (median 4.1 mm
at 0.1 times the nodes, 0.7 mm at 4 times, 1.27 mm in training), which is what the sweep
measures:

```bash
bash scripts/run_recipe.sh inference holdout1322_surface_rr80_to_rr40_mgn \
    inference.raw_data_dir_test=$CARDIAC_DATA_ROOT_TR3_RESAMPLED/p010 \
    reader.graph_edges=knn_and_wall reader.graph_surface_dir=$CARDIAC_DATA_ROOT_TR3/test \
    inference.output_dir_pred=./predicted_vtps_p010 inference.output_dir_exact=./exact_vtps_p010
```

The pose sweep is not run for MeshGraphNet.

> The `_mgn` configs have not been trained yet.

### Other points on the same surface

Every run of a subject has the same surface nodes, so a trained network has only ever
seen one set of points per heart. `scripts/resample_dataset.py` writes a copy of a split
with new points drawn on the triangles of each surface. A new point is a weighted sum of
the three corners of one triangle, so it lies on the surface, and its displacement is the
same weighted sum of the corner displacements: for these linear triangles that is the
simulation's own value at that point, not an approximation. `--method poisson` (default)
keeps a minimum distance between points, which gives roughly even spacing;
`--method area_random` draws independent points, with gaps and clumps; `--density` sets
the number of points as a multiple of the node count.

To test a trained model on other points, write resampled copies of the test split into
one root, predict them and score them like any other split:

```bash
python scripts/resample_dataset.py --source $CARDIAC_DATA_ROOT_TR3 --output $R \
    --split test --out-split poisson1x_s0
bash scripts/run_recipe.sh inference <config> inference.raw_data_dir_test=$R/poisson1x_s0 \
    inference.output_dir_pred=./predicted_vtps_poisson1x_s0 \
    inference.output_dir_exact=./exact_vtps_poisson1x_s0
python scripts/evaluate.py --data-root $R --target-frame 48 --split poisson1x_s0 <run dirs>
```

To train on other points, the `_resample` configs (one for each of the four networks,
for example `holdout1322_surface_rr80_to_rr40_resample`) read their training runs from
`$CARDIAC_DATA_ROOT_TR3_RESAMPLED/train`, written with
`--split train` (Poisson, same number of points as nodes, a different cloud for every
run). Validation and inference read the original nodes, so their numbers compare
directly with the configs they were copied from. The clouds are fixed for the whole
training: the recipe loads every sample once, so they cannot be redrawn in each step.

The `_fullrot_resample` configs combine both: resampled training runs, each put in a
random orientation in every step. `holdout1322_surface_rr80_to_rr40_poseaug_resample`
is the same with rotations of up to 15 degrees.

> The `_resample` configs have not been trained yet.

### A few simulations of the new heart

How many simulations of a heart does the model need before it predicts that heart well?
Two series of configs train on the first 5, 10, 20, 40, 60 or 80 training runs of TR-1322 (by
file name; the test and validation runs of TR-1322 are never used for training):

| Series | Starts from | Training steps |
|---|---|---|
| `holdout1322_surface_rr80_to_rr40_finetune1322_nNN` | final weights of `holdout1322_surface_rr80_to_rr40` (TR-1311 and TR-1321) | 6,000, learning rate from 0.00001 |
| `tr1322_surface_rr80_to_rr40_nNN` | random weights | 20,000, learning rate from 0.0001 |

The number of epochs differs between sizes so that the number of steps does not. The
learning rate and step count of the fine-tuning series were fixed before any run and
are not tuned.

Both series read their runs from `train_tr1322/`, a folder of links to the TR-1322
files of `train/`. Make it once:

```bash
mkdir $CARDIAC_DATA_ROOT_TR3/train_tr1322
ln -s $CARDIAC_DATA_ROOT_TR3/train/tr1322_*.vtp $CARDIAC_DATA_ROOT_TR3/train_tr1322/
```

A fine-tuning run needs its starting weights copied before the first training job:

```bash
scripts/start_from_checkpoint.sh holdout1322_surface_rr80_to_rr40 \
    holdout1322_surface_rr80_to_rr40_finetune1322_n05
sbatch scripts/sherlock/train.sbatch holdout1322_surface_rr80_to_rr40_finetune1322_n05
```

The script copies the model file only, as epoch 0, so the recipe loads the weights and
starts its optimizer and learning-rate schedule afresh. The recipe would also recompute
the coordinate mean and standard deviation from the new training runs; the fine-tuning
configs instead use `cardiac_surrogate.datapipes.frozen_stats`, which reads them from
the stats folder of the run the weights come from. Inference and `scripts/evaluate.py`
are unchanged; the fine-tuned models are also scored on TR-1311 and TR-1321, which
shows how much of the earlier training they keep.

A model fine-tuned on TR-1322 alone forgets the hearts it was trained on (with 10 runs:
0.31 mm on TR-1322, but 1.9 mm on TR-1311 and TR-1321, up from 0.2 mm). The
`holdout1322_surface_rr80_to_rr40_finetune1322_replay_nNN` configs therefore also train
on NN runs of each of those two subjects. They read `train_first_nNN/`, links to the
first NN training files of every subject:

```bash
for n in 05 10 20 40 60 80; do
    mkdir $CARDIAC_DATA_ROOT_TR3/train_first_n$n
    for s in tr1311 tr1321 tr1322; do
        ls $CARDIAC_DATA_ROOT_TR3/train/${s}_*.vtp | head -n $((10#$n)) \
            | xargs -I{} ln -s {} $CARDIAC_DATA_ROOT_TR3/train_first_n$n/
    done
done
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
