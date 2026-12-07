"""Draw new points on a triangle surface and carry nodal fields over to them.

Every run of one heart uses the same surface nodes. Resampling replaces them with points
drawn on the triangles, so a model can be trained or tested on a point set it has not
seen. Each new point is a weighted sum of the three corners of one triangle
(barycentric weights), so it lies on the surface by construction, and a nodal field is
carried over with the same weights. For the linear triangles of the simulation output
this is the simulation's own interpolant, not a new approximation.
"""

from __future__ import annotations

import numpy as np

METHODS = ("poisson", "area_random")


def triangle_corners(faces: np.ndarray) -> np.ndarray:
    """Corner indices ``(M, 3)`` from the flat VTK array ``[3, i, j, k, 3, i, j, k, ...]``."""
    triangles = np.asarray(faces).reshape(-1, 4)
    if not (triangles[:, 0] == 3).all():
        raise ValueError("resampling needs an all-triangle surface")
    return triangles[:, 1:]


def triangle_areas(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    a, b, c = (points[corners[:, k]] for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def single_label_triangles(labels: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Mask of the triangles whose three corners carry the same label.

    Pass it as ``allowed`` to keep sampled points away from the seams between labelled
    regions. This leaves a gap one triangle wide along every seam, so the default is to
    sample everywhere and label points with ``dominant_corner_labels``.
    """
    corner_labels = np.asarray(labels)[corners]
    return (corner_labels[:, 0] == corner_labels[:, 1]) & (corner_labels[:, 0] == corner_labels[:, 2])


def dominant_corner_labels(labels: np.ndarray, corners: np.ndarray, triangle: np.ndarray,
                          weights: np.ndarray) -> np.ndarray:
    """Label of each sampled point: that of the corner of its triangle with the
    largest weight. Labels such as ``region`` cannot be averaged; on a triangle that
    joins two regions the points are shared out between them."""
    nearest = corners[triangle, np.argmax(weights, axis=1)]
    return np.asarray(labels)[nearest]


def interpolate(values: np.ndarray, corners: np.ndarray, triangle: np.ndarray,
                weights: np.ndarray) -> np.ndarray:
    """Nodal ``values`` (``(N,)`` or ``(N, C)``) at the sampled points."""
    values = np.asarray(values, dtype=np.float64)
    at_corners = values[corners[triangle]]                       # (n, 3) or (n, 3, C)
    if at_corners.ndim == 2:
        return (weights * at_corners).sum(axis=1)
    return (weights[:, :, None] * at_corners).sum(axis=1)


def _candidates(areas: np.ndarray, n: int, rng: np.random.Generator):
    """``n`` points spread evenly by area: a triangle index and barycentric weights each."""
    triangle = rng.choice(len(areas), size=n, p=areas / areas.sum())
    # Square-root trick: uniform over the triangle, not crowded towards one corner.
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    weights = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)
    return triangle, weights


def _thin(positions: np.ndarray, min_distance: float) -> np.ndarray:
    """Indices kept by dart throwing: go through the points in order and drop every later
    point closer than ``min_distance`` to one already kept."""
    from scipy.spatial import cKDTree

    pairs = cKDTree(positions).query_pairs(min_distance, output_type="ndarray")
    # Neighbour lists in compressed form, both directions.
    first = np.concatenate([pairs[:, 0], pairs[:, 1]])
    second = np.concatenate([pairs[:, 1], pairs[:, 0]])
    order = np.argsort(first, kind="stable")
    second = second[order]
    start = np.searchsorted(first[order], np.arange(len(positions) + 1))
    dropped = np.zeros(len(positions), dtype=bool)
    for i in range(len(positions)):
        if not dropped[i]:
            near = second[start[i]:start[i + 1]]
            dropped[near[near > i]] = True
    return np.flatnonzero(~dropped)


def fit_min_distance(points: np.ndarray, corners: np.ndarray, n: int, rng: np.random.Generator,
                     allowed: np.ndarray | None = None, oversample: float = 5.0,
                     tolerance: float = 0.01) -> float:
    """Spacing for which ``sample_surface(..., method="poisson")`` returns about ``n`` points.

    Found by bisection on one draw of candidates. Fit it once per surface and density and
    pass it to every later call, so that clouds drawn with other seeds share one spacing.
    """
    areas = _allowed_areas(points, corners, allowed)
    triangle, weights = _candidates(areas, int(oversample * n), rng)
    positions = interpolate(points, corners, triangle, weights)
    spacing = np.sqrt(areas.sum() / n)                 # side of one point's share of area
    low, high = 0.3 * spacing, 1.5 * spacing
    for _ in range(30):
        middle = 0.5 * (low + high)
        count = len(_thin(positions, middle))
        if abs(count - n) <= tolerance * n:
            return middle
        low, high = (middle, high) if count > n else (low, middle)
    return 0.5 * (low + high)


def _allowed_areas(points, corners, allowed):
    areas = triangle_areas(points, corners)
    if allowed is not None:
        areas = np.where(allowed, areas, 0.0)
    if not areas.sum() > 0:
        raise ValueError("no triangle with positive area to sample from")
    return areas


def sample_surface(points: np.ndarray, corners: np.ndarray, n: int, rng: np.random.Generator,
                   method: str = "poisson", min_distance: float | None = None,
                   allowed: np.ndarray | None = None, oversample: float = 5.0):
    """Draw points on the surface. Returns ``(triangle, weights)``.

    ``triangle`` is the index of the triangle each point lies on and ``weights`` its
    ``(n, 3)`` barycentric weights (non-negative, summing to one); use ``interpolate`` to
    get positions and fields.

    ``method="area_random"`` gives exactly ``n`` independent points, evenly spread by area
    but with random gaps and clumps. ``method="poisson"`` draws ``oversample * n``
    such points and thins them so that no two are closer than ``min_distance``
    (see ``fit_min_distance``; fitted here when not given), which gives roughly even
    spacing; the number of points is then close to ``n`` but not exact.
    ``allowed`` is a mask of the triangles that may be sampled.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got '{method}'")
    areas = _allowed_areas(points, corners, allowed)
    if method == "area_random":
        return _candidates(areas, n, rng)
    if min_distance is None:
        min_distance = fit_min_distance(points, corners, n, rng, allowed, oversample)
    triangle, weights = _candidates(areas, int(oversample * n), rng)
    kept = _thin(interpolate(points, corners, triangle, weights), min_distance)
    return triangle[kept], weights[kept]


def resample_split(source_root, output_root, split: str, out_split: str | None = None,
                   method: str = "poisson", density: float = 1.0, seed: int = 0,
                   shared_cloud: bool = False, overwrite: bool = False) -> dict:
    """Write ``<output_root>/<out_split>/`` with every run of ``<source_root>/<split>/``
    resampled.

    Points are drawn on the input geometry of each run (reference mesh plus the first
    displacement frame in the file) with ``density`` times the run's node count. Each
    output file is a point cloud (no triangles) holding the reference positions, every
    ``displacement_tKKK`` array and ``region``, so the reader and ``scripts/evaluate.py``
    use it like any other split. Other point arrays are not carried over.

    Every run gets its own cloud, drawn from ``seed`` and the run ID; with
    ``shared_cloud`` all runs of a subject share one (drawn from ``seed`` and the subject).
    The Poisson spacing is fitted once per subject. ``global_features.json`` and
    ``parameters_raw.json`` are copied if the output root does not have them, and a
    record of the settings is written to ``resample_<out_split>.json``.
    """
    import json
    import shutil
    import zlib
    from pathlib import Path

    import pyvista as pv

    from cardiac_surrogate.conventions import displacement_name, frames_available, subject_of

    source_root, output_root = Path(source_root), Path(output_root)
    out_split = out_split or split
    if not out_split.isidentifier():
        raise ValueError(f"out_split must be a plain name such as 'train', got '{out_split}'")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got '{method}'")
    if not density > 0:
        raise ValueError(f"density must be positive, got {density}")
    files = sorted((source_root / split).glob("*.vtp"))
    if not files:
        raise FileNotFoundError(f"no .vtp files in {source_root / split}")
    out_dir = output_root / out_split
    if out_dir.resolve() == (source_root / split).resolve():
        raise ValueError("output folder is the source folder")
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} is not empty (pass overwrite to replace its files)")
    out_dir.mkdir(parents=True, exist_ok=True)

    def generator(name: str) -> np.random.Generator:
        return np.random.default_rng([seed, zlib.crc32(name.encode())])

    spacing: dict[str, float] = {}
    runs = {}
    for path in files:
        run_id = path.stem
        subject = subject_of(run_id) or "all"
        mesh = pv.read(path)
        corners = triangle_corners(mesh.faces)
        names = list(mesh.point_data.keys())
        frames = frames_available(names)
        if not frames:
            raise KeyError(f"{path}: no displacement arrays")
        reference = np.asarray(mesh.points, dtype=np.float64)
        shape = reference + np.asarray(mesh.point_data[displacement_name(frames[0])], np.float64)
        n = max(1, round(density * len(reference)))

        if method == "poisson" and subject not in spacing:
            spacing[subject] = fit_min_distance(shape, corners, n, generator(f"fit {subject}"))
        triangle, weights = sample_surface(
            shape, corners, n, generator(subject if shared_cloud else run_id), method,
            spacing.get(subject))

        cloud = pv.PolyData(interpolate(reference, corners, triangle, weights).astype(np.float32))
        for frame in frames:
            name = displacement_name(frame)
            cloud.point_data[name] = interpolate(
                mesh.point_data[name], corners, triangle, weights).astype(np.float32)
        if "region" in names:
            cloud.point_data["region"] = dominant_corner_labels(
                mesh.point_data["region"], corners, triangle, weights)
        cloud.save(out_dir / path.name)
        runs[run_id] = len(triangle)

    for name in ("global_features.json", "parameters_raw.json"):
        if (source_root / name).is_file() and not (output_root / name).exists():
            shutil.copy2(source_root / name, output_root / name)
    counts = np.array(list(runs.values()))
    record = {
        "source": str(source_root / split), "method": method, "density": density, "seed": seed,
        "shared_cloud": shared_cloud, "min_distance": spacing, "n_runs": len(runs),
        "points_per_run": {"min": int(counts.min()), "mean": float(counts.mean()),
                           "max": int(counts.max())},
    }
    (output_root / f"resample_{out_split}.json").write_text(json.dumps(record, indent=2))
    return record
