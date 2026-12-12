"""Naming conventions shared by the dataset, the extraction step and the readers.

See docs/dataset.md for the full description of the dataset.
"""

from __future__ import annotations

import re

SPLITS = ("train", "validation", "test")

# Point-data arrays that do not change in time. Every one that exists in a source
# file is copied into the compact dataset.
STATIC_FIELDS = (
    "fiber",
    "sheet",
    "sheet_normal",
    "region",
    "surface_tag",
    "bc_tag",
    "aha_segment",
    "rv_segment",
    "uvc_long",
    "uvc_trans",
    "uvc_circ",
    "robin_stiffness",
    "normal",            # outward unit normal of the stored surface (scripts/add_normals.py)
    "volume_node_id",
)

# Model parameters varied between runs, in the order models receive them. Values in
# global_features.json are scaled to [0, 1].
PARAMETERS = ("tau_max", "param_a", "param_a4f", "b", "b4f")

# Value of the "region" point array for the slab the heart is embedded in; every other
# value is heart tissue.
SLAB_REGION = 2

# Where the PhysicsNeMo recipe's inference writes predictions inside a run folder, and
# where the baselines write theirs so one evaluation script reads both.
PREDICTION_SUBDIR = "predicted_vtps/rank0"


def prediction_subdir(split: str = "test") -> str:
    """Folder inside a run folder holding the predictions for one split of the dataset.

    The test split uses the recipe's default, ``predicted_vtps/rank0``. Predictions for
    another split go beside it, e.g. ``predicted_vtps_train/rank0``, so that they are never
    mistaken for test results.
    """
    if split == "test":
        return PREDICTION_SUBDIR
    if not split.isidentifier():
        raise ValueError(f"split must be a plain name such as 'train', got '{split}'")
    return f"predicted_vtps_{split}/rank0"

# Static point arrays that are direction vectors: they turn with the heart when a dataset
# is rotated into a common pose (see data/align.py).
STATIC_VECTOR_FIELDS = ("fiber", "sheet", "sheet_normal", "normal")

_FRAME_SUFFIX = re.compile(r"_t(\d{3})$")


def frame_array_name(field: str, frame: int) -> str:
    """Name of the point-data array holding ``field`` at saved frame ``frame``.

    Frame indices are always those of the original simulation output (000-079),
    also in the compact dataset, so ``displacement_t048`` means the same thing
    everywhere.
    """
    if frame < 0 or frame > 999:
        raise ValueError(f"frame index out of range: {frame}")
    return f"{field}_t{frame:03d}"


def displacement_name(frame: int) -> str:
    return frame_array_name("displacement", frame)


def frames_available(array_names, field: str = "displacement") -> list[int]:
    """Sorted frame indices for which ``<field>_tKKK`` exists in ``array_names``."""
    frames = []
    for name in array_names:
        match = _FRAME_SUFFIX.search(name)
        if match and name[: match.start()] == field:
            frames.append(int(match.group(1)))
    return sorted(frames)


_RUN_SEPARATOR = "_run_"


def qualified_run_id(subject: str, run_id: str) -> str:
    """Run ID that is unique across subjects: ``("tr1311", "run_017") -> "tr1311_run_017"``."""
    if not subject.isalnum() or not subject.islower():
        raise ValueError(f"subject ID must be lowercase letters and digits, got '{subject}'")
    if not run_id.startswith("run_"):
        raise ValueError(f"run ID must look like 'run_017', got '{run_id}'")
    return f"{subject}_{run_id}"


def subject_of(run_id: str) -> str | None:
    """Subject part of a qualified run ID, or ``None`` for a plain ``run_017``."""
    subject, separator, _ = run_id.partition(_RUN_SEPARATOR)
    return subject if separator and subject else None
