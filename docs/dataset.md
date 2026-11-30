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
- **Split** (`splits.json`, fixed seed): 88 train / 10 validation / 14 test.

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

## How the reader uses it

`cardiac_surrogate.readers.surface_vtp.Reader(frames=[0, 48])` returns, for each run,
positions at the listed frames. The first frame is the network input and the rest are the
targets. The recipe's datapipe then normalizes positions with training-set statistics;
the parameters are used as given.
