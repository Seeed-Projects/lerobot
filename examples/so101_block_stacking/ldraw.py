#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Turn an official LDraw part into a triangle mesh MuJoCo can render.

    python -m examples.so101_block_stacking.ldraw 3437

LDraw parts are not self-contained: a part file references subparts (`s\\...`) and
primitives (`stud7.dat`, `box5.dat`, ...) with a 3x4 transform each, recursively. This
resolves the whole tree against the official library, flattens it into one list of
triangles, and writes an OBJ.

Winding follows the LDraw BFC rules -- a subfile's winding flips when its transform is
mirrored (negative determinant) and when it is preceded by `0 BFC INVERTNEXT`. The
Duplo brick's hollow underside is built exactly that way (an inverted `box5`), so
ignoring BFC produces a mesh with its cavity turned inside out.

The mesh is used for **visuals only**. MuJoCo collides meshes by their convex hull,
which would fill the hollow underside and the gaps between studs; the collision shape
is built from primitives instead (see `pieces.py`).

Parts from the LDraw library are CC BY 4.0.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from .assets import CACHE_DIR, write_if_changed

logger = logging.getLogger(__name__)

LIBRARY = "https://library.ldraw.org/library/official"
LDU_M = 0.0004  # one LDraw unit is 0.4 mm

# LDraw is -Y up; MuJoCo is +Z up. This is a proper rotation (det = +1), so it maps
# outward-facing triangles to outward-facing triangles.
LDRAW_TO_MJ = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _cache_dir() -> Path:
    return CACHE_DIR.parent / "ldraw"


def _fetch(name: str) -> Path:
    """Download one library file (part, subpart or primitive) into the cache."""
    rel = name.replace("\\", "/").lower()
    dst = _cache_dir() / rel
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Parts and subparts live under parts/, primitives under p/. Try both.
    for folder in ("parts", "p"):
        # The library rejects urllib's default User-Agent with a 403.
        req = Request(f"{LIBRARY}/{folder}/{rel}", headers={"User-Agent": "lerobot-so101-sim/1.0"})
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.part")
        try:
            with urlopen(req, timeout=30) as resp, tmp.open("wb") as fh:  # noqa: S310 - fixed https host
                shutil.copyfileobj(resp, fh)
            os.replace(tmp, dst)  # atomic: a concurrent reader never sees half a file
            return dst
        except HTTPError as exc:
            if exc.code != 404:
                raise
    raise FileNotFoundError(f"{name!r} is not in the official LDraw library")


class _Mesher:
    def __init__(self):
        self.tris: list[np.ndarray] = []

    def load(self, name: str, xform: np.ndarray, invert: bool, depth: int = 0) -> None:
        if depth > 32:
            raise RecursionError(f"LDraw reference chain too deep at {name}")
        ccw = True  # LDraw's default winding for certified files
        certified = False
        invert_next = False

        for raw in _fetch(name).read_text(errors="replace").splitlines():
            tok = raw.split()
            if not tok:
                continue
            kind = tok[0]

            if kind == "0":
                meta = [t.upper() for t in tok[1:]]
                if meta[:1] == ["BFC"]:
                    if "INVERTNEXT" in meta:
                        invert_next = True
                    if "NOCERTIFY" in meta:
                        certified = False
                    elif "CERTIFY" in meta or "CW" in meta or "CCW" in meta:
                        certified = True
                    if "CW" in meta:
                        ccw = False
                    elif "CCW" in meta:
                        ccw = True
                continue

            if kind == "1" and len(tok) >= 15:
                v = [float(t) for t in tok[2:14]]
                local = np.eye(4)
                local[:3, 3] = v[0:3]
                local[:3, :3] = np.array(v[3:12]).reshape(3, 3)
                child = xform @ local
                mirrored = np.linalg.det(local[:3, :3]) < 0
                self.load(" ".join(tok[14:]), child, invert ^ mirrored ^ invert_next, depth + 1)
                invert_next = False
                continue

            if kind in ("3", "4"):
                n = 3 if kind == "3" else 4
                pts = np.array([float(t) for t in tok[2 : 2 + 3 * n]]).reshape(n, 3)
                pts = pts @ xform[:3, :3].T + xform[:3, 3]
                quads = [(0, 1, 2)] if n == 3 else [(0, 1, 2), (0, 2, 3)]
                for a, b, c in quads:
                    tri = pts[[a, b, c]]
                    if not certified:
                        # Unknown winding: emit both faces so it renders from either side.
                        self.tris += [tri, tri[::-1]]
                        continue
                    front_is_ccw = ccw != invert
                    self.tris.append(tri if front_is_ccw else tri[::-1])
            invert_next = False


def build_mesh(part: str) -> tuple[np.ndarray, np.ndarray]:
    """Resolve `part` (e.g. "3437") into (vertices [m, MuJoCo frame], faces).

    The origin is moved to the centre of the brick body (not counting studs) so that it
    matches the body frame used for the collision geometry.
    """
    name = part if part.endswith(".dat") else f"{part}.dat"
    mesher = _Mesher()
    mesher.load(name, np.eye(4), invert=False)
    if not mesher.tris:
        raise ValueError(f"{part} produced no geometry")
    tris = np.array(mesher.tris)  # (n, 3, 3) in LDU, LDraw frame

    # LDraw bricks have their origin on the top face of the body; the body spans y >= 0.
    body_bottom = tris[..., 1].max()
    centre = np.array([0.0, body_bottom / 2.0, 0.0])
    tris = (tris - centre) @ LDRAW_TO_MJ.T * LDU_M

    flat = tris.reshape(-1, 3)
    key = np.round(flat / 1e-7).astype(np.int64)
    uniq, inverse = np.unique(key, axis=0, return_inverse=True)
    verts = np.zeros((len(uniq), 3))
    verts[inverse.ravel()] = flat
    faces = inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    return verts, faces


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Positive when faces wind counter-clockwise seen from outside."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def crease_normals(verts: np.ndarray, faces: np.ndarray, crease_deg: float = 30.0) -> np.ndarray:
    """One normal per face corner, (n_faces, 3, 3), smoothed only across gentle edges.

    Left to itself MuJoCo averages the normals of every face meeting at a vertex, and the
    brick's corners are shared by faces at right angles: its big flat faces then render
    with folds of light and shade across them, as if the plastic were crumpled. Averaging
    only faces within `crease_deg` keeps flat faces flat and the studs round.
    """
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(b - a, c - a)  # length = 2 * area, so the sums below are area-weighted
    unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    cos_crease = np.cos(np.radians(crease_deg))
    by_vertex: dict[int, list[int]] = {}
    for f, tri in enumerate(faces):
        for v in tri:
            by_vertex.setdefault(int(v), []).append(f)
    out = np.zeros((len(faces), 3, 3))
    for f, tri in enumerate(faces):
        for k, v in enumerate(tri):
            near = [g for g in by_vertex[int(v)] if unit[g] @ unit[f] >= cos_crease]
            n = fn[near].sum(axis=0)
            out[f, k] = n / max(np.linalg.norm(n), 1e-30)
    return out


def write_obj(part: str, dst: Path) -> Path:
    verts, faces = build_mesh(part)
    if signed_volume(verts, faces) < 0:  # safety net; BFC handling should make this rare
        faces = faces[:, ::-1]
    normals = crease_normals(verts, faces).reshape(-1, 3)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# LDraw part {part}, converted for MuJoCo. Source: {LIBRARY} (CC BY 4.0)\n"]
    lines += [f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in verts]
    lines += [f"vn {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in normals]
    lines += [
        f"f {a + 1}//{3 * i + 1} {b + 1}//{3 * i + 2} {c + 1}//{3 * i + 3}\n"
        for i, (a, b, c) in enumerate(faces)
    ]
    write_if_changed(dst, "".join(lines))
    return dst


def ensure_part_mesh(part: str, meshdir: Path) -> Path:
    """OBJ for `part` inside `meshdir`, converting on first use."""
    dst = meshdir / f"ldraw_{part}_n.obj"  # "_n": with normals; older caches had none
    if not dst.exists():
        logger.info("Converting LDraw part %s to %s", part, dst)
        write_obj(part, dst)
    return dst


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    for p in sys.argv[1:] or ["3437"]:
        v, f = build_mesh(p)
        lo, hi = v.min(0), v.max(0)
        print(f"{p}: {len(v)} vertices, {len(f)} triangles")
        print(
            f"  extent (mm): x {lo[0] * 1e3:+.2f}..{hi[0] * 1e3:+.2f}  y {lo[1] * 1e3:+.2f}..{hi[1] * 1e3:+.2f}"
            f"  z {lo[2] * 1e3:+.2f}..{hi[2] * 1e3:+.2f}"
        )
        print(f"  signed volume {signed_volume(v, f) * 1e9:.1f} mm^3")
