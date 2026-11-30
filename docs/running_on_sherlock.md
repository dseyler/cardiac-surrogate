# Running on Sherlock

Training runs inside NVIDIA's PhysicsNeMo container (tag `26.08`, PhysicsNeMo 2.2.0)
through Apptainer. Everything is kept on `$SCRATCH`, which is purged after 90 days of
inactivity, so copy results you want to keep elsewhere.

> This procedure has not yet been run end to end. Update this note when it has.

## One-time setup

```bash
cd $SCRATCH
git clone <this repository> cardiac-surrogate && cd cardiac-surrogate
scripts/setup_external.sh                      # PhysicsNeMo v2.2.0 into external/

cp scripts/sherlock/env.example.sh scripts/sherlock/env.sh   # then edit if needed
source scripts/sherlock/env.sh

sbatch scripts/sherlock/pull_image.sbatch      # downloads the container, roughly 20 GB
```

Copy the compact dataset (see [dataset.md](dataset.md)) to `$CARDIAC_DATA_ROOT`. It must
contain `train/`, `validation/`, `test/` and `global_features.json`.

## Smoke test

Two epochs on an interactive GPU node, to confirm the data loads and a checkpoint is written:

```bash
srun -p gpu -G 1 -C "GPU_GEN:TUR|GPU_GEN:AMP|GPU_GEN:LOV|GPU_GEN:HPR" \
     -c 8 --mem=32G -t 1:00:00 --pty bash
source $SCRATCH/cardiac-surrogate/scripts/sherlock/env.sh
apptainer exec --nv $CARDIAC_IMAGE bash $CARDIAC_REPO/scripts/run_recipe.sh \
    train tr1311_surface_rr80_to_rr40 \
    experiment_name=smoke training.epochs=2 training.validation_freq=1 training.save_checkpoint_freq=1
```

Expect a loss printed for each epoch, a validation MSE table, and a checkpoint under
`$CARDIAC_RUNS_DIR/smoke/checkpoints/`. Delete `$CARDIAC_RUNS_DIR/smoke` afterwards.

## Training

```bash
source scripts/sherlock/env.sh
sbatch scripts/sherlock/train.sbatch tr1311_surface_rr80_to_rr40
```

Outputs go to `$CARDIAC_RUNS_DIR/tr1311_surface_rr80_to_rr40/`. Submitting the same
command again resumes from the latest checkpoint. To watch progress:

```bash
tail -f cardiac_train_<jobid>.log
```

## Inference on the test runs

In an interactive GPU session:

```bash
apptainer exec --nv $CARDIAC_IMAGE bash $CARDIAC_REPO/scripts/run_recipe.sh \
    inference tr1311_surface_rr80_to_rr40
```

This writes predicted and exact RR40 surfaces for each test run to `predicted_vtps/` and
`exact_vtps/` in the run folder, with a per-node `difference` array in mm.

## Known unknowns

- The GPU constraint excludes Pascal and Volta cards on the assumption that the
  container's CUDA 13 no longer supports them. If jobs queue for too long, check
  `nvidia-smi` on other node types before widening it.
- With two frames the recipe computes acceleration statistics that are undefined (NaN).
  The one-shot model does not read them. If training fails for that reason, add an
  intermediate frame: `reader.frames=[0,24,48] training.num_time_steps=3 model.out_dim=6`.
