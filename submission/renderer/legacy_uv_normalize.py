#!/usr/bin/env python3
"""Reproduce the legacy flattened-OBJ to tifxyz normalization raster.

The legacy public-segment workflow:
  1. rigidly rotates flattened UV coordinates into a consistent orientation;
  2. measures UV-to-3D scale;
  3. rasterizes the complete UV bounding box onto ceil(extent / step) samples,
     with both UV extrema mapped to the first and last samples.

This utility intentionally keeps all geometry and interpolation in float32,
matching the historical C++ converter and the tifxyz storage dtype.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    uvs: list[list[float]] = []
    vertex_faces: list[list[int]] = []
    uv_faces: list[list[int]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "vt":
                uvs.append([float(value) for value in fields[1:3]])
            elif fields[0] == "f":
                if len(fields) != 4:
                    continue
                vf: list[int] = []
                tf: list[int] = []
                for token in fields[1:4]:
                    indices = token.split("/")
                    vf.append(int(indices[0]) - 1)
                    tf.append(int(indices[1]) - 1)
                vertex_faces.append(vf)
                uv_faces.append(tf)

    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(vertex_faces, dtype=np.int32),
        np.asarray(uv_faces, dtype=np.int32),
    )


def directional_scale(
    vertices: np.ndarray,
    uvs: np.ndarray,
    vertex_faces: np.ndarray,
    uv_faces: np.ndarray,
) -> np.ndarray:
    scales = np.zeros(2, dtype=np.float64)
    total_weight = 0.0

    for vf, tf in zip(vertex_faces, uv_faces):
        p0, p1, p2 = vertices[vf]
        uv0, uv1, uv2 = uvs[tf]
        e1_uv = uv1 - uv0
        e2_uv = uv2 - uv0
        det = float(e1_uv[0] * e2_uv[1] - e1_uv[1] * e2_uv[0])
        area = 0.5 * abs(det)
        if area < 1.0e-12:
            continue
        e1_3d = p1 - p0
        e2_3d = p2 - p0
        dp_du = (float(e2_uv[1]) * e1_3d - float(e1_uv[1]) * e2_3d) / det
        dp_dv = (-float(e2_uv[0]) * e1_3d + float(e1_uv[0]) * e2_3d) / det
        scales[0] += float(np.linalg.norm(dp_du)) * area
        scales[1] += float(np.linalg.norm(dp_dv)) * area
        total_weight += area

    if total_weight == 0.0:
        return np.ones(2, dtype=np.float64)
    return scales / total_weight


def rotate_uv(uvs: np.ndarray, degrees: float) -> np.ndarray:
    theta = math.radians(degrees)
    rotation = np.asarray(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    return np.asarray(uvs, dtype=np.float64) @ rotation.T


def vertex_uvs(
    vertex_count: int,
    uvs: np.ndarray,
    vertex_faces: np.ndarray,
    uv_faces: np.ndarray,
) -> np.ndarray:
    result = np.full((vertex_count, 2), np.nan, dtype=np.float64)
    for vf, tf in zip(vertex_faces, uv_faces):
        result[vf] = uvs[tf]
    if not np.isfinite(result).all():
        raise ValueError("OBJ contains face vertices without UV coordinates")
    return result


def z_alignment_angle(
    vertices: np.ndarray,
    uvs: np.ndarray,
    vertex_faces: np.ndarray,
    uv_faces: np.ndarray,
) -> int:
    """Deterministic version of the legacy integer-degree Z alignment."""
    per_vertex_uv = vertex_uvs(len(vertices), uvs, vertex_faces, uv_faces)
    z = np.asarray(vertices[:, 2], dtype=np.float64)
    best_angle = 0
    best_correlation = -np.inf
    for angle in range(360):
        theta = math.radians(angle)
        rotated_v = (
            per_vertex_uv[:, 0] * math.sin(theta)
            + per_vertex_uv[:, 1] * math.cos(theta)
        )
        correlation = float(np.corrcoef(-rotated_v, z)[0, 1])
        if correlation > best_correlation:
            best_angle = angle
            best_correlation = correlation
    return (best_angle + 180) % 360


def rasterize(
    vertices: np.ndarray,
    uvs: np.ndarray,
    vertex_faces: np.ndarray,
    uv_faces: np.ndarray,
    step: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    uv_min = np.min(uvs, axis=0)
    uv_max = np.max(uvs, axis=0)
    uv_range = uv_max - uv_min
    measured_scale = directional_scale(vertices, uvs, vertex_faces, uv_faces)
    full_resolution = np.asarray(uv_range, dtype=np.float64) * measured_scale
    width = max(2, int(math.ceil(float(full_resolution[0]) / step)))
    height = max(2, int(math.ceil(float(full_resolution[1]) / step)))

    # Historical normalization mapped both UV extrema onto the finite grid.
    grid_uv = np.empty_like(uvs, dtype=np.float32)
    grid_uv[:, 0] = (uvs[:, 0] - uv_min[0]) / uv_range[0] * (width - 1)
    grid_uv[:, 1] = (uvs[:, 1] - uv_min[1]) / uv_range[1] * (height - 1)

    points = np.full((height, width, 3), -1.0, dtype=np.float32)
    for vf, tf in zip(vertex_faces, uv_faces):
        pos = vertices[vf]
        tri = grid_uv[tf]
        x0 = max(0, int(math.floor(float(np.min(tri[:, 0])))) - 1)
        x1 = min(width - 1, int(math.ceil(float(np.max(tri[:, 0])))) + 1)
        y0 = max(0, int(math.floor(float(np.min(tri[:, 1])))) - 1)
        y1 = min(height - 1, int(math.ceil(float(np.max(tri[:, 1])))) + 1)

        a, b, c = tri
        v0 = c - a
        v1 = b - a
        dot00 = np.float32(np.dot(v0, v0))
        dot01 = np.float32(np.dot(v0, v1))
        dot11 = np.float32(np.dot(v1, v1))
        denominator = np.float32(dot00 * dot11 - dot01 * dot01)
        if denominator == 0.0:
            continue
        inverse = np.float32(1.0) / denominator

        for row in range(y0, y1 + 1):
            for col in range(x0, x1 + 1):
                if points[row, col, 0] != -1.0:
                    continue
                v2 = np.asarray([col, row], dtype=np.float32) - a
                dot02 = np.float32(np.dot(v0, v2))
                dot12 = np.float32(np.dot(v1, v2))
                bary_u = np.float32((dot11 * dot02 - dot01 * dot12) * inverse)
                bary_v = np.float32((dot00 * dot12 - dot01 * dot02) * inverse)
                bary_0 = np.float32(1.0 - bary_u - bary_v)
                if bary_0 >= 0.0 and bary_v >= 0.0 and bary_u >= 0.0:
                    points[row, col] = (
                        bary_0 * pos[0] + bary_v * pos[1] + bary_u * pos[2]
                    )

    return points, measured_scale, full_resolution


def save_tifxyz(output: Path, points: np.ndarray, step: float) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for channel, name in enumerate("xyz"):
        Image.fromarray(points[:, :, channel], mode="F").save(
            output / f"{name}.tif",
            compression="tiff_lzw",
        )

    valid = points[:, :, 0] >= 0.0
    if np.any(valid):
        bbox = [
            [float(value) for value in np.min(points[valid], axis=0)],
            [float(value) for value in np.max(points[valid], axis=0)],
        ]
    else:
        bbox = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    metadata = {
        "bbox": bbox,
        "format": "tifxyz",
        "scale": [1.0 / step, 1.0 / step],
        "type": "seg",
        "uuid": output.name,
    }
    (output / "meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_obj", type=Path)
    parser.add_argument("output_tifxyz", type=Path)
    parser.add_argument("--step", type=float, default=20.0)
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument("--rotation-degrees", type=float)
    orientation.add_argument("--align-z", action="store_true")
    args = parser.parse_args()

    vertices, uvs, vertex_faces, uv_faces = load_obj(args.input_obj)
    angle = 0.0
    if args.rotation_degrees is not None:
        angle = args.rotation_degrees
    elif args.align_z:
        angle = float(z_alignment_angle(vertices, uvs, vertex_faces, uv_faces))
    if angle:
        uvs = np.asarray(rotate_uv(uvs, angle), dtype=np.float32)

    points, measured_scale, full_resolution = rasterize(
        vertices,
        uvs,
        vertex_faces,
        uv_faces,
        args.step,
    )
    save_tifxyz(args.output_tifxyz, points, args.step)
    valid = int(np.count_nonzero(points[:, :, 0] >= 0.0))
    print(
        json.dumps(
            {
                "rotation_degrees": angle,
                "shape": [int(points.shape[0]), int(points.shape[1])],
                "valid_points": valid,
                "directional_scale": measured_scale.tolist(),
                "full_resolution": full_resolution.tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
