# Running on Sherlock

Training runs in a Python virtual environment with PhysicsNeMo 2.2.0 and CUDA 12 builds
of PyTorch and Warp, used inside a Debian Python container
(`scripts/sherlock/in_env.sh` runs a command there). Two Sherlock constraints lead to this:
the GPU driver (R550, CUDA 12.4) is too old for NVIDIA's CUDA 13 PhysicsNeMo container,
and the OS (CentOS 7) is too old for current PyTorch wheels. Everything is kept on
`$SCRATCH`, which is purged after 90 days of inactivity, so copy results you want to keep elsewhere.

> Setup and the smoke test have been run (one A40: about 20 s per epoch, 6.8 GB of GPU
> memory). Full training and inference have not yet been run; update this note when they have.

## One-time setup

```bash
cd $SCRATCH
git clone <this repository> cardiac-surrogate && cd cardiac-surrogate
scripts/setup_external.sh                      # PhysicsNeMo v2.2.0 into external/

cp scripts/sherlock/env.example.sh scripts/sherlock/env.sh   # then edit if needed
source scripts/sherlock/env.sh

bash scripts/sherlock/setup_venv.sh            # Python environment, a few GB, ~10 minutes
```

For the MeshGraphNet (`_mgn`) configs only, build the second environment, which adds
PyTorch Geometric and `torch_scatter` and uses PyTorch 2.12 (the newest PyTorch with a
`torch_scatter` build); the main environment is not touched:

```bash
bash scripts/sherlock/setup_venv.sh --gnn      # into $CARDIAC_GNN_VENV
```

Submit those jobs with `CARDIAC_VENV=$CARDIAC_GNN_VENV sbatch ...`.

Then, on a GPU node, confirm that PyTorch and Warp can both use the GPU:

```bash
scripts/sherlock/in_env.sh python scripts/sherlock/check_gpu.py
```

Copy the compact dataset (see [dataset.md](dataset.md)) to `$CARDIAC_DATA_ROOT`. It must
contain `train/`, `validation/`, `test/` and `global_features.json`.

## Smoke test

Two epochs on an interactive GPU node, to confirm the data loads and a checkpoint is written:

```bash
srun -p gpu -G 1 -C "GPU_GEN:TUR|GPU_GEN:AMP|GPU_GEN:LOV|GPU_GEN:HPR" \
     -c 8 --mem=32G -t 1:00:00 --pty bash
cd $SCRATCH/cardiac-surrogate && source scripts/sherlock/env.sh
scripts/sherlock/in_env.sh bash scripts/run_recipe.sh train tr1311_surface_rr80_to_rr40 \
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
cd $SCRATCH/cardiac-surrogate && source scripts/sherlock/env.sh
scripts/sherlock/in_env.sh bash scripts/run_recipe.sh inference tr1311_surface_rr80_to_rr40
```

This writes predicted and exact RR40 surfaces for each test run to `predicted_vtps/` and
`exact_vtps/` in the run folder, with a per-node `difference` array in mm.

As a batch job, for one or several configs:

```bash
sbatch scripts/sherlock/inference.sbatch tr1311_surface_rr80_to_rr40 tr1311_surface_rr80_to_rr40_mlp
```

With `--splits train,validation,test` before the config names it also predicts the
training and validation runs, into `predicted_vtps_train/` and
`predicted_vtps_validation/` (see "Leaving one subject out" in [baselines.md](baselines.md)).

## Baselines and comparison

See [baselines.md](baselines.md). The classical baselines need no GPU:

```bash
cd $SCRATCH/cardiac-surrogate && source scripts/sherlock/env.sh
scripts/sherlock/in_env.sh python scripts/run_classical_baselines.py --target-frame 48
scripts/sherlock/in_env.sh python scripts/evaluate.py --target-frame 48 \
    $CARDIAC_RUNS_DIR/tr1311_surface_rr80_to_rr40*
```

`evaluate.py` scores every run folder that has predictions, so run it again after
inference for GeoTransolver or the MLP. The MLP trains like GeoTransolver:

```bash
sbatch scripts/sherlock/train.sbatch tr1311_surface_rr80_to_rr40_mlp
```

## Known unknowns

- The GPU constraint excludes Pascal and Volta cards, which have not been tried. If jobs
  queue for too long, run `check_gpu.py` on one of those nodes before widening it.
- If Sherlock's GPU driver is upgraded to R580 or newer, the PhysicsNeMo container
  (`nvcr.io/nvidia/physicsnemo/physicsnemo:26.08`) becomes an option again. Building it
  with `apptainer pull` crashed in `mksquashfs`; packing the unpacked image with
  `/usr/sbin/mksquashfs` worked.
- With two frames the recipe computes acceleration statistics that are undefined (NaN).
  The one-shot model does not read them. If training fails for that reason, add an
  intermediate frame: `reader.frames=[0,24,48] training.num_time_steps=3 model.out_dim=6`.
