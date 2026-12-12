# Dataset

This describes the simulation dataset as it was generated, and the compact copy used for
training. The specification originally given to the data generator is in
[dataset_spec.md](dataset_spec.md); where the two differ, this file is correct.

## Simulations

- **Subject:** TR-1311, biventricular geometry imaged at RR80 (the onset of atrial systole).
- **Solver:** svMultiPhysics (finite-strain solid mechanics, linear tetrahedra) coupled to
  a closed-loop svZeroDSolver circulation model.
- **Material:** Holzapfel-Ogden passive myocardium with fibre-direction active stress.
- **One cardiac cycle per run** (period 0.705 s), started from a prestrained state at RR80
  and a shared circulation initial condition. This is the first beat, not a periodic
  limit cycle.
- Geometry, mesh and fibres are identical in every run; only the parameters below change.

### Sampled parameters

128 points of a scrambled Sobol sequence over 5 parameters, each applied to both ventricles.

| Key | Meaning | Units | Min | Max | Scale |
|---|---|---|---|---|---|
| `tau_max` | Peak active fibre stress | Pa | 0 | 100000 | linear |
| `param_a` | Isotropic stiffness *a* | Pa | 40 | 500 | log |
| `param_a4f` | Fibre stiffness *a_f* | Pa | 0 | 10000 | linear |
| `b` | Isotropic exponent | - | 0.5 | 20 | log |
| `b4f` | Fibre exponent | - | 0.5 | 20 | log |

`global_features.json` holds each parameter scaled to [0, 1] (linear in the value, or in
its log10 for log-scaled parameters). These scaled values are what the network receives.
`parameters_raw.json` holds physical values and per-run results (volumes, ejection
fraction, `ed_frame`, `es_frame`, status).

### Runs

- **112 converged, 16 failed.** Failed runs keep their IDs and have no mesh files.
- **The failures cluster at low `b`:** 14 of the 16 have `b` < 1.3, and 12 of the 18 runs
  with `b` < 0.85 failed. A model trained on this data has little support there.
- **Split** (`splits.json`, fixed seed): 88 train / 10 validation / 14 test when the
  single-subject experiments were run. The split was regenerated when the other subjects
  were added (see below), so the single-subject compact dataset keeps the older one.

### Three subjects

TR-1321 and TR-1322 were simulated with the same 128-point design, the same circulation
model and the same timing as TR-1311, so `run_017` has the same parameter values in all
three and frame 048 is RR40 in each. Geometry, mesh and fibres differ between subjects.

| Subject | Surface nodes | Converged runs | Train / validation / test |
|---|---|---|---|
| TR-1311 | 34,798 | 112 | 89 / 9 / 14 |
| TR-1321 | 34,027 | 118 | 95 / 9 / 14 |
| TR-1322 | 31,334 | 115 | 92 / 9 / 14 |

The three `splits.json` files share one split by run ID: the same 14 test and 9 validation
parameter sets in every subject. Results on this split are not comparable with those of
the earlier single-subject split.

## Frames and cardiac phases

Each run saves 80 frames, `000` to `079`. Frame *k* is *k* x 0.0088125 s after the start
of the beat, the same in every run.

| Frame | Phase | Note |
|---|---|---|
| 000 | RR80 | The imaged geometry. Mesh points; displacement is zero by definition. |
| 016 | RR0 | |
| 048 | RR40 | Target of the current experiment. |
| per run | End-diastole | `ed_frame`: frame of maximum LV volume (typically 16-19). |
| per run | End-systole | `es_frame`: frame of minimum LV volume (median 55). |

Frame *k* corresponds to RR(80 + 1.25 *k*) mod 100. Fixed frames are fixed times, not
physiological events: RR40 is not each run's simulated end-systole. In runs with almost no
active stress the heart barely contracts and `ed_frame` / `es_frame` are poorly defined.

## Mesh files

Each converged run has a tetrahedral volume mesh (108,742 nodes) and a triangle surface
mesh (34,798 nodes, 69,584 triangles; the exterior of the volume mesh). All arrays are
point data.

**Per frame** (`<name>_tKKK`):

| Array | Components | Content |
|---|---|---|
| `displacement` | 3 | mm, relative to the mesh points. Position = points + displacement. |
| `stress` | 6 | Cauchy stress, Pa, ordered XX, YY, ZZ, XY, YZ, XZ. |
| `strain` | 6 | Green-Lagrange strain relative to frame 000 (prestrain not included). |
| `fiber_stress`, `fiber_strain` | 1 | Along the fibre direction. |

**Static:**

| Array | Content |
|---|---|
| `fiber`, `sheet`, `sheet_normal` | Unit vectors. The sheet directions are synthetic and mechanically inactive. `fiber` is zero in the slab blocks. |
| `region` | 1 LV myocardium, 2 valve-plane slab blocks, 3 LV basal cap, 4 RV myocardium, 5 RV basal cap. |
| `surface_tag` | 0 interior, 1 LV endocardium, 2 RV endocardium, 3 epicardium, 4 base. |
| `bc_tag` | 0 none, 1 LV cavity pressure, 2 RV cavity pressure, 3 epicardial Robin, 4 basal Robin. |
| `aha_segment`, `rv_segment` | LV 17-segment and RV 15-segment labels; 0 elsewhere. |
| `uvc_long`, `uvc_trans`, `uvc_circ` | Universal ventricular coordinates; negative sentinel values where unmapped. |
| `robin_stiffness` | Epicardial spring stiffness, Pa/m. |
| `prestrain_def_grad` | Prestrain deformation gradient, 9 components (full dataset only). |
| `volume_node_id` | Surface files only: index of the node in the volume mesh. |

**The slab blocks** (`region == 2`) are passive blocks that close the cavities at the valve
plane. They are part of the solver mesh but not of the heart, and make up 3,647 of the
surface nodes. The current experiment keeps them.

Units: mm, s, Pa, mL.

## Compact dataset

`scripts/extract_compact_dataset.py` writes the copy that training reads:

```
<compact dataset>/
├── manifest.json            # source, frames, fields, code commit, date
├── global_features.json     # copied from the full dataset
├── parameters_raw.json
├── splits.json
├── train/run_XXX.vtp        # 88 files
├── validation/run_XXX.vtp   # 10 files
└── test/run_XXX.vtp         # 14 files
```

Each file holds the surface mesh, the static arrays, and `displacement_tKKK` for the
selected frames only (by default every 4th frame, 000 to 076). **Frame indices are the
original ones**, so `displacement_t048` is RR40 in both datasets. Stress and strain are
left out unless requested with `--fields`.

### Surface normals

`python scripts/add_normals.py <compact dataset>` adds the point array `normal` to every
file of a compact dataset, in place: the unit normal of the stored (RR80) surface at each
node, pointing out of the tissue (away from the wall on the epicardium, into the blood on
the endocardium). It is the area-weighted mean of the normals of the node's triangles; the
direction comes from the triangle winding, which the script first checks is closed,
consistent and outward. A file is replaced only after its rewritten copy has been read back
and found identical in points, triangles and every array it had, and a file that already
has the array is skipped. An extraction or alignment made later copies the array and
rotates it with the heart. Resampled point clouds (`scripts/resample_dataset.py`) and
rotated test sets do not carry it.

A config uses it as a node input with `reader.static_fields: [normal]`,
`datapipe.static_features: [normal]` and `model.functional_dim: 6` (the `_normals`
configs). The recipe standardizes each component with training-set statistics.

### Several subjects in one dataset

Given several sources, the script writes one dataset in which every heart is in a common
pose and every run ID carries its subject:

```bash
python scripts/extract_compact_dataset.py \
    --source tr1311=<TR-1311 dataset> --source tr1321=<TR-1321 dataset> \
    --source tr1322=<TR-1322 dataset> --reference tr1311 --output <aligned dataset>
```

- **Run IDs** become `<subject>_run_XXX` in the file names, `global_features.json`,
  `splits.json` and `parameters_raw.json`. Each subject keeps its own split.
- **Pose.** Each heart is moved to `x' = R (x - c)`: `c` is the area-weighted centroid of
  its RR80 surface, so every heart is centred at the origin, and `R` rotates it about
  that point onto the reference subject. `R` is found from the shape alone (iterative
  closest point between the surface nodes); no labels, fibres or landmarks are used. The
  reference subject has `R` = identity. Displacements and the fibre, sheet and
  sheet-normal vectors are rotated with `R`; tensor fields such as stress are refused.
- **Undoing it.** `manifest.json` records `c` and `R` per subject, with the rotation angle
  and the mean surface distance to the reference before and after rotating. A position
  goes back to the original frame as `x = R^T x' + c`. Distances, and so all errors in
  mm, are the same in both frames.
- **Why not principal axes.** For these hearts they fit worse than centring alone and
  left the direction of the axes ambiguous (one heart came out turned by 180 degrees).

For TR-1311, TR-1321 and TR-1322 the centred hearts are about 2.0 mm apart on average
(mean nearest-surface-node distance), and about 1.8 mm after rotations of roughly 6 and 9
degrees.

## How the reader uses it

The reader needs no change for several subjects: it takes the file name as the run ID
and accepts a different node count in every file. Its optional `subjects` setting
restricts the training and validation splits to some of the subjects, for example
`{train: [tr1311, tr1321], validation: [tr1322]}` to leave TR-1322 out of training;
the sample counts in the config must then equal the number of files selected.

`cardiac_surrogate.readers.surface_vtp.Reader(frames=[0, 48])` returns, for each run,
positions at the listed frames. The first frame is the network input and the rest are the
targets. The recipe's datapipe then normalizes positions with training-set statistics;
the parameters are used as given.

A file may also be a point cloud without triangles, as `scripts/resample_dataset.py`
writes: a copy of a split with new points drawn on each surface, holding the reference
positions, every `displacement_tKKK` array and `region` (the label of the dominant corner
of the point's triangle), and nothing else. See
[baselines.md](baselines.md#other-points-on-the-same-surface).
