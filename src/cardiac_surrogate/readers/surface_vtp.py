"""Reader for cardiac surface meshes, for the PhysicsNeMo crash recipe's datapipe.

The recipe's datapipe (``datapipe.CrashBaseDataset``) calls a reader as::

    srcs, dsts, point_data, global_features = reader(
        data_dir=..., num_samples=..., split=..., global_features_filepath=..., logger=...
    )

This reader loads one ``run_XXX.vtp`` per simulation from ``data_dir`` and returns the
positions at a chosen list of saved frames. The first frame in the list is the model
input (the reference mesh); the remaining frames are the prediction targets.

It differs from the recipe's stock VTP reader in that it reads only the frames it is
asked for, by name, and fails loudly when something is missing.

For the recipe's graph datapipe (MeshGraphNet) it can also return graph edges, built from
the input surface: see ``graph_edges``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyvista as pv

from cardiac_surrogate.conventions import displacement_name, frames_available, subject_of

GRAPH_EDGES = (None, "triangles", "triangles_and_wall", "knn_and_wall")


class Reader:
    """Load selected frames of cardiac surface simulations.

    Parameters
    ----------
    frames:
        Saved-frame indices to load, in the order the model sees them. ``frames[0]`` is
        the input geometry; ``frames[1:]`` are the targets. For RR80 -> RR40 this is
        ``[0, 48]``.
    static_fields:
        Names of time-independent point arrays to pass through to the datapipe (needed
        only for arrays listed under ``datapipe.static_features``). ``None`` passes every
        array that is not a per-frame array.
    subjects:
        For a dataset with several subjects: which subjects each split reads, e.g.
        ``{"train": ["tr1311", "tr1321"], "validation": ["tr1322"]}`` to train on two
        subjects and validate on a third. A split that is not listed reads every file.
        Only ``train`` and ``validation`` can be listed. ``None`` reads every file.
    graph_edges:
        Edges to return for the graph datapipe, from the input surface (``mesh.points``):
        ``None`` (none; the point-cloud datapipe ignores them), ``"triangles"`` (the
        triangle edges) or ``"triangles_and_wall"`` (also one edge per node through the
        wall to the surface on the other side; see ``data.graph_edges``). Each edge is
        returned once; the datapipe adds the reverse direction. For files without
        triangles (point clouds drawn on the surface, ``scripts/resample_dataset.py``):
        ``"knn_and_wall"``, the 6 nearest points on the same closed surface and one edge
        through the wall, built against the original surface of the same run, read from
        ``graph_surface_dir`` (``data.graph_edges.cloud_graph_edges``).
    graph_surface_dir:
        Folder with the original surface of every run (same file name), for
        ``graph_edges: knn_and_wall``.
    """

    def __init__(
        self,
        frames: Sequence[int],
        static_fields: Sequence[str] | None = None,
        subjects: Mapping[str, Sequence[str]] | None = None,
        graph_edges: str | None = None,
        graph_surface_dir: str | None = None,
    ):
        frames = [int(f) for f in frames]
        if len(frames) < 2:
            raise ValueError("frames must list the input frame and at least one target frame")
        if len(set(frames)) != len(frames):
            raise ValueError(f"frames contains duplicates: {frames}")
        self.frames = frames
        self.static_fields = None if static_fields is None else list(static_fields)
        self.subjects = _check_subjects(subjects)
        if graph_edges not in GRAPH_EDGES:
            raise ValueError(f"graph_edges must be one of {GRAPH_EDGES}, not {graph_edges!r}")
        if graph_edges == "knn_and_wall" and graph_surface_dir is None:
            raise ValueError("graph_edges: knn_and_wall needs graph_surface_dir")
        self.graph_edges = graph_edges
        self.graph_surface_dir = None if graph_surface_dir is None else Path(graph_surface_dir)

    def __call__(
        self,
        data_dir: str,
        num_samples: int,
        split: str | None = None,
        global_features_filepath: str | None = None,
        logger=None,
        **kwargs,
    ):
        run_files = find_run_files(data_dir)
        wanted = self.subjects.get(split)
        if wanted is not None:
            run_files = _keep_subjects(run_files, wanted, split, data_dir, num_samples)
            if logger is not None:
                logger.info(f"{split}: {len(run_files)} runs of subjects {wanted}")
        if len(run_files) < num_samples:
            raise ValueError(
                f"{split or 'dataset'}: {num_samples} samples requested but only "
                f"{len(run_files)} .vtp files found in {data_dir}"
            )
        run_files = run_files[:num_samples]

        all_global = None
        if global_features_filepath is not None:
            all_global = load_global_features(global_features_filepath)

        # The recipe's inference script needs one mesh file per frame to write its
        # predictions into; the stock reader produces them for every non-training split.
        write_templates = split not in ("train", "validation")

        srcs, dsts, point_data, global_features = [], [], [], []
        for path in run_files:
            run_id = path.stem
            if logger is not None:
                logger.info(f"Reading {path.name} (frames {self.frames})")
            mesh = pv.read(path)
            coords, static = self._extract(mesh, path)

            if all_global is None:
                global_features.append({})
            elif run_id in all_global:
                global_features.append(dict(all_global[run_id]))
            else:
                raise KeyError(f"run '{run_id}' not found in {global_features_filepath}")

            if write_templates:
                _write_frame_templates(mesh, coords, Path(f"./output_{run_id}"))

            point_data.append({"coords": coords, "point_data": static})
            surface = None
            if self.graph_edges == "knn_and_wall":
                surface = pv.read(self.graph_surface_dir / path.name)
            edges = _edges(mesh, self.graph_edges, logger, surface)
            srcs.append(edges[:, 0])
            dsts.append(edges[:, 1])

        return srcs, dsts, point_data, global_features

    def _extract(self, mesh: pv.DataSet, path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return positions ``[T, N, 3]`` at the selected frames and the static arrays."""
        names = list(mesh.point_data.keys())
        missing = [f for f in self.frames if displacement_name(f) not in names]
        if missing:
            raise KeyError(
                f"{path}: no displacement array for frame(s) {missing}. "
                f"Frames in this file: {frames_available(names)}"
            )

        points = np.asarray(mesh.points, dtype=np.float32)
        coords = np.stack(
            [points + np.asarray(mesh.point_data[displacement_name(f)], dtype=np.float32)
             for f in self.frames]
        )
        if not np.isfinite(coords).all():
            raise ValueError(f"{path}: non-finite positions in frames {self.frames}")

        if self.static_fields is None:
            keep = [n for n in names if not _is_frame_array(n)]
        else:
            absent = [n for n in self.static_fields if n not in names]
            if absent:
                raise KeyError(f"{path}: static field(s) {absent} not found")
            keep = self.static_fields
        static = {n: np.asarray(mesh.point_data[n]) for n in keep}
        return coords, static


# Every run of a subject has the same input surface, so its edges are built once per
# process. Keyed by a hash of the points and triangles.
_EDGE_CACHE: dict[str, np.ndarray] = {}


def _edges(mesh: pv.DataSet, kind: str | None, logger=None,
           surface: pv.DataSet | None = None) -> np.ndarray:
    """Graph edges ``[E, 2]`` of the input, or none for ``kind=None``. ``surface`` is the
    original surface of a point cloud (``kind="knn_and_wall"``)."""
    if kind is None:
        return np.zeros((0, 2), dtype=np.int64)
    from cardiac_surrogate.data.graph_edges import (
        cloud_graph_edges,
        n_components,
        surface_graph_edges,
        triangle_edges,
    )

    points, faces = np.asarray(mesh.points), np.asarray(mesh.faces)
    key = kind + ":" + hashlib.sha1(points.tobytes() + faces.tobytes()).hexdigest()
    if surface is not None:
        key += ":" + hashlib.sha1(np.asarray(surface.points).tobytes()
                                  + np.asarray(surface.faces).tobytes()).hexdigest()
    if key not in _EDGE_CACHE:
        if kind == "triangles":
            edges = triangle_edges(faces)
        elif kind == "triangles_and_wall":
            edges = surface_graph_edges(points, faces)
        else:
            edges = cloud_graph_edges(points, surface.points, surface.faces)
        _EDGE_CACHE[key] = edges
        if logger is not None:
            logger.info(f"graph edges ({kind}): {len(edges)} edges on {len(points)} nodes, "
                        f"{n_components(len(points), edges)} connected piece(s)")
    return _EDGE_CACHE[key]


def find_run_files(data_dir: str | os.PathLike) -> list[Path]:
    """All ``.vtp`` files directly inside ``data_dir``, sorted by name."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {data_dir}")
    return sorted(p for p in data_dir.iterdir() if p.suffix.lower() == ".vtp")


_FILTERABLE_SPLITS = ("train", "validation")


def _check_subjects(subjects: Mapping[str, Sequence[str]] | None) -> dict[str, list[str]]:
    """Validate the ``subjects`` argument and return it as ``{split: [subject, ...]}``."""
    if subjects is None:
        return {}
    if not isinstance(subjects, Mapping):
        raise TypeError(
            "subjects must map a split to a list of subject IDs, "
            f"e.g. {{'train': ['tr1311']}}; got {subjects!r}"
        )
    checked = {}
    for split, ids in subjects.items():
        if split not in _FILTERABLE_SPLITS:
            raise ValueError(
                f"subjects can be set for {_FILTERABLE_SPLITS} only, not '{split}': "
                "inference predicts every file in the test folder"
            )
        if isinstance(ids, str) or not ids:
            raise ValueError(f"subjects.{split} must be a non-empty list of subject IDs, got {ids!r}")
        checked[split] = [str(s) for s in ids]
    return checked


def _keep_subjects(
    run_files: list[Path], wanted: list[str], split: str, data_dir, num_samples: int
) -> list[Path]:
    """The files of the wanted subjects; their number must be exactly ``num_samples``."""
    kept = [p for p in run_files if subject_of(p.stem) in wanted]
    absent = [s for s in wanted if not any(subject_of(p.stem) == s for p in kept)]
    if absent:
        raise ValueError(f"{split}: no files of subject(s) {absent} in {data_dir}")
    if len(kept) != num_samples:
        # Taking the first num_samples files by name would drop a whole subject.
        raise ValueError(
            f"{split}: {num_samples} samples requested but subjects {wanted} have "
            f"{len(kept)} .vtp files in {data_dir}; the two must be equal"
        )
    return kept


def _is_frame_array(name: str) -> bool:
    stem, sep, suffix = name.rpartition("_t")
    return bool(sep) and bool(stem) and len(suffix) == 3 and suffix.isdigit()


def load_global_features(path: str | os.PathLike) -> dict[str, dict[str, float]]:
    """Read ``global_features.json``: ``{run_id: {parameter: scaled value}}``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"global features file not found: {path}")
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise TypeError(f"{path} must map run IDs to {{feature: value}} dictionaries")
    return data


def _write_frame_templates(mesh: pv.DataSet, coords: np.ndarray, out_dir: Path) -> None:
    """Write ``frame_000.vtp``, ``frame_001.vtp``, ... holding the mesh at each selected frame."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for j, pos in enumerate(coords):
        frame_mesh = pv.PolyData(pos.copy(), mesh.faces.copy())
        frame_mesh.point_data["displacement"] = pos - coords[0]
        frame_mesh.save(out_dir / f"frame_{j:03d}.vtp")
