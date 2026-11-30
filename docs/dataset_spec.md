# Cardiac simulation dataset: output specification

> This is the specification that was given to the data generator. The dataset that was
> produced deviates from it in places (80 frames, frame 000 at RR80, a single beat);
> [dataset.md](dataset.md) describes what actually exists.

## Purpose

This dataset will train a neural surrogate (GeoTransolver, from the NVIDIA PhysicsNeMo
crash recipe) that takes an end-diastolic cardiac mesh plus a few scalar model parameters
and predicts the deformed geometry through the cardiac cycle, end-systole in particular.

The training code reads one file per simulation and one JSON of per-run parameters. This
document lists what each simulation must write so the data can be used without rerunning
anything. Items marked **required** are hard requirements of the training code or cannot
be recovered afterwards. Where your solver makes something impractical, say so in the
manifest (section 7) rather than silently changing it.

## 1. Experiment design

- **128 runs**, sampled with a **scrambled Sobol sequence**. Use all 128 points
  (128 = 2^7 keeps the sequence balanced); do not skip or drop any. Record the seed.
- **Vary 4 to 6 parameters.** More than about 8 is too many for 128 runs. Fill in the table
  below before generating, and keep everything else fixed.
- Sample any parameter whose range spans more than about one order of magnitude on a
  **log scale**.
- Choose ranges in which the solver converges. A failed run leaves a hole in the design.
- Use the **same heart geometry, mesh and fiber field for every run** unless told
  otherwise. If any of these differ between runs, say so in the manifest.

| Parameter | Symbol / solver name | Units | Min | Max | Scale (linear/log) |
|---|---|---|---|---|---|
| Active contraction magnitude | _fill in_ | | | | |
| Passive stiffness | _fill in_ | | | | |
| _others, fill in_ | | | | | |

## 2. Run naming and folder layout

Run IDs are `run_000` to `run_127`, where the number is the Sobol point index. Every file
for a run uses that ID as its filename stem (**required**: the training code matches
parameters to meshes by filename stem).

```
cardiac_dataset/
├── manifest.md                 # section 7
├── parameters_raw.json         # section 5
├── global_features.json        # section 5
├── splits.json                 # section 6
├── volume/
│   ├── run_000.vtu             # tetrahedral mesh, all frames
│   └── ...
├── surface/
│   ├── run_000.vtp             # triangle surface mesh, all frames
│   └── ...
└── traces/
    ├── run_000.csv             # section 4
    └── ...
```

## 3. Mesh files

Write two files per run: the tetrahedral volume mesh (`.vtu`) and the triangle surface
mesh (`.vtp`). Each file holds **all frames of that run** as separate point-data arrays.
If a single file per run is impractical, write one file per frame as
`run_000/frame_000.vtu` with the same array names, and note it in the manifest.

Store all arrays as **point data**, in **float32**.

### 3.1 Frames

- **100 frames per run**, indexed `000` to `099`.
- **Frame 000 is end-diastole** (**required**: the training code treats the first frame as
  the undeformed input).
- Frames 001 to 099 cover the rest of one cardiac cycle at **uniform time spacing**, using
  the **same frame times in every run**.
- If the simulation runs several beats, save the last (converged) beat.

### 3.2 Geometry (required)

| Item | Requirement |
|---|---|
| Mesh points | Node coordinates **at end-diastole** (frame 000). |
| `displacement_t000` ... `displacement_t099` | 3-component displacement of each node **relative to the end-diastolic position**. `displacement_t000` is all zeros. Position at frame k = points + `displacement_tk`. |
| Node ordering | Identical in every frame of a run. No remeshing during the run. |
| Connectivity | Cells written normally (tets in the `.vtu`, triangles in the `.vtp`). |

If the solver starts from an unloaded (stress-free) geometry and inflates to end-diastole,
its native displacements are relative to the unloaded state. Convert them as above, and
also save the unloaded coordinates as a point array `coords_unloaded` (3 components).

### 3.3 Static per-node fields (required where they exist)

One array each, no time suffix.

| Array name | Components | Content |
|---|---|---|
| `fiber` | 3 | Fiber direction at end-diastole, unit vector. |
| `sheet` | 3 | Sheet direction, unit vector. |
| `sheet_normal` | 3 | Sheet-normal direction, unit vector. |
| `region` | 1 | Integer label: LV free wall, septum, RV, etc. List the codes in the manifest. |
| `surface_tag` | 1 | Integer label: 0 interior, then endocardium (per cavity), epicardium, base. List the codes. |
| `bc_tag` | 1 | Integer label for the boundary condition applied at the node (0 = none). List the codes. |
| `aha_segment` | 1 | AHA segment number, if available. |
| _any spatially varying material property_ | 1 | One array per property, named after the solver's name for it. |

If fibers are defined per element rather than per node, also write node-averaged,
re-normalized versions under the names above.

### 3.4 Time-varying per-node fields (save if possible)

Save at every frame if file size allows. If not, skip them and state in the manifest how
they can be regenerated by post-processing.

| Array name | Components | Content |
|---|---|---|
| `stress_t000` ... `stress_t099` | 6 | Cauchy stress tensor, ordered XX, YY, ZZ, XY, YZ, XZ. |
| `strain_t000` ... `strain_t099` | 6 | Green-Lagrange strain, same ordering. State the reference configuration (end-diastole preferred) in the manifest. |
| `fiber_stress_t000` ... | 1 | Stress along the fiber direction. |
| `fiber_strain_t000` ... | 1 | Strain along the fiber direction. |
| `active_tension_t000` ... | 1 | Only if active tension varies in space. |

Use the exact pattern `<name>_t<3-digit frame index>`. The training code finds a field's
time series by that prefix and sorts by the number.

### 3.5 Surface file extras

The `.vtp` carries the same arrays as the `.vtu`, restricted to surface nodes, plus:

| Array name | Components | Content |
|---|---|---|
| `volume_node_id` | 1 | Index of the matching node in the run's `.vtu` (0-based). |

## 4. Per-run traces

`traces/run_XXX.csv`, one row per **solver time step** (not per saved frame), with a
header row. Columns:

- `time` (seconds, from the start of the saved beat)
- `frame` (index of the saved frame written at this step, blank otherwise)
- `lv_pressure`, `lv_volume`
- `rv_pressure`, `rv_volume` (if the model is biventricular)

## 5. Parameter files

**`parameters_raw.json`**: every sampled parameter in physical units, plus derived
per-run results. Keyed by run ID.

```json
{
  "run_000": {
    "sobol_index": 0,
    "active_tension_max": 85000.0,
    "passive_stiffness": 1200.0,
    "status": "converged",
    "es_frame": 34,
    "edv": 142.1,
    "esv": 61.8,
    "ejection_fraction": 0.565,
    "wall_time_s": 5230
  }
}
```

- `status` is one of `converged`, `failed`, `partial`. Include failed runs here with their
  parameters; do not renumber the remaining runs.
- `es_frame` is the saved frame with minimum LV volume.

**`global_features.json`**: the model's conditioning inputs. Keyed by run ID, containing
**only the sampled parameters, each scaled to [0, 1]** over its sampling range (after the
log transform for log-scaled parameters). The training code does not normalize these, so
the scaling must be done here (**required**). All values must be plain numbers. Include
only runs with status `converged`.

```json
{
  "run_000": { "active_tension_max": 0.4375, "passive_stiffness": 0.8125 }
}
```

## 6. Train / validation / test split

No extra simulations are needed; the split is taken from the 128 runs.

- Exclude runs that did not converge.
- Shuffle the remaining run IDs with a fixed, recorded seed and assign them
  **100 train / 12 validation / 16 test** (scale proportionally if runs failed).
- Write the assignment to `splits.json`:

```json
{ "seed": 0, "train": ["run_003", "..."], "validation": ["..."], "test": ["..."] }
```

Do not move mesh files into per-split folders; that is done downstream.

## 7. Manifest

`manifest.md` at the dataset root, stating:

- Solver name and version, constitutive models, and all **fixed** parameter values.
- Units of coordinates, time, pressure, stress and every parameter.
- Sobol seed, and the completed parameter table from section 1.
- Node and cell counts of the volume and surface meshes, and whether geometry, mesh and
  fibers are identical across runs.
- Cycle length, the time of each of the 100 frames, and which beat was saved.
- The reference configuration used for displacement and for strain.
- Meaning of every integer code in `region`, `surface_tag` and `bc_tag`.
- Any deviation from this specification, and how skipped fields can be regenerated.
- List of failed or partial runs with the reason.

## 8. Checks before delivery

- [ ] 128 run IDs present in `parameters_raw.json`; every converged run has a `.vtu`, a
      `.vtp` and a trace file with a matching stem.
- [ ] Every mesh file has exactly 100 displacement arrays, and `displacement_t000` is zero.
- [ ] Points + `displacement_t<es_frame>` reproduces the solver's end-systolic geometry
      for a spot-checked run.
- [ ] No NaN or infinite values in any array.
- [ ] Node count is constant across frames within a run.
- [ ] `volume_node_id` maps surface points onto identical volume coordinates.
- [ ] Every value in `global_features.json` lies in [0, 1], and its keys are identical
      for every run.
- [ ] `splits.json` covers each converged run exactly once.
- [ ] LV volume in the trace at frame 000 is the maximum (end-diastole) for a
      spot-checked run.

## 9. Report back

Along with the data, report:

1. The final parameter list and ranges.
2. Node and cell counts, and total dataset size on disk.
3. Whether stress and strain were saved at every frame, at fewer frames, or not at all.
4. How many runs failed and where in parameter space.
5. Anything in this specification that the solver could not satisfy.
