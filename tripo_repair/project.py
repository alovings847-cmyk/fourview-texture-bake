# SPDX-License-Identifier: GPL-3.0-or-later
"""Orthographic visibility and UV rasterization. Arrays use a bottom-left origin."""
import numpy as np

VIEWS = ("front", "back", "left", "right")


def fragments(triangle, size):
    points = triangle * size - 0.5
    low = np.maximum(np.ceil(points.min(axis=0)).astype(int), 0)
    high = np.minimum(np.floor(points.max(axis=0)).astype(int), size - 1)
    if np.any(low > high):
        return
    a, b, c = points
    u, v = b - a, c - a
    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) < 1e-8:
        return
    y, x = np.ogrid[low[1]:high[1]+1, low[0]:high[0]+1]
    dx, dy = x - a[0], y - a[1]
    s = (dx * v[1] - dy * v[0]) / det
    t = (u[0] * dy - u[1] * dx) / det
    weights = np.stack((1 - s - t, s, t), axis=-1)
    row, col = np.nonzero((weights >= -1e-6).all(axis=-1))
    if len(row):
        return row + low[1], col + low[0], weights[row, col]


def project(vertices, triangle_indices, uv, frames, sources, size):
    if uv.min() < -1e-5 or uv.max() > 1.00001:
        raise ValueError("UV 必须位于同一个 0–1 UV 图块内")
    triangles = vertices[triangle_indices]
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    screens = []
    for frame, source in zip(frames, sources):
        right, up, outward = np.asarray(frame["axes"])
        scale = frame["scale"]
        offsets = vertices - frame["center"]
        xy = np.column_stack((offsets @ right, offsets @ up)) / scale + 0.5
        depth = offsets @ outward
        side = source.shape[0]
        zbuffer = np.full((side, side), -np.inf, np.float32)
        for indices in triangle_indices:
            hit = fragments(xy[indices], side)
            if hit is not None:
                y, x, weights = hit
                zbuffer[y, x] = np.maximum(zbuffer[y, x], weights @ depth[indices])
        screens.append((xy, depth, zbuffer, normals @ outward, source, scale))
    result = np.zeros((size, size, 4), np.float32)
    interior = np.zeros((size, size), dtype=bool)
    used = np.zeros_like(interior)
    for index, (indices, triangle_uv) in enumerate(zip(triangle_indices, uv)):
        hit = fragments(triangle_uv, size)
        if hit is None:
            continue
        y, x, bary = hit
        strict = (bary > 1e-5).all(axis=1)
        if np.any(strict & interior[y, x]):
            raise ValueError("发现重叠 UV。请先展开一套不重叠的 UV")
        interior[y[strict], x[strict]] = True
        used[y, x] = True
        color = np.zeros((len(x), 3), dtype=np.float32)
        total = np.zeros(len(x), dtype=np.float32)
        strength = np.zeros_like(total)
        for xy, depth, zbuffer, facing, source, scale in screens:
            cosine = facing[index]
            if cosine <= 0.08:
                continue
            side = source.shape[0]
            coords = np.clip((bary @ xy[indices] * side).astype(int), 0, side - 1)
            sx, sy = coords.T
            z = bary @ depth[indices]
            # Allow the depth change across half a raster pixel on a slanted surface.
            tolerance = 0.75 * scale / (side * cosine)
            visible = np.abs(z - zbuffer[sy, sx]) <= tolerance
            pixels = source[sy, sx]
            coverage = pixels[:, 3] * visible
            weight = cosine ** 4 * coverage
            color += pixels[:, :3] * weight[:, None]
            total += weight
            strength = np.maximum(strength, coverage * min(1, (cosine - 0.08) / 0.22))
        keep = (total > 0) & (strength >= result[y, x, 3])
        row, col = y[keep], x[keep]
        result[row, col, :3] = color[keep] / total[keep, None]
        result[row, col, 3] = strength[keep]
    covered = np.count_nonzero(result[:, :, 3])
    if not covered:
        raise ValueError("没有可回投像素。检查法线方向和修图透明度")
    # Bleed beyond UV borders for texture filtering, leaving unseen UVs untouched.
    for _ in range(4):
        for dest, source, occupied in (
            (result[1:], result[:-1], used[1:]), (result[:-1], result[1:], used[:-1]),
            (result[:, 1:], result[:, :-1], used[:, 1:]),
            (result[:, :-1], result[:, 1:], used[:, :-1]),
        ):
            fill = (dest[:, :, 3] == 0) & ~occupied & (source[:, :, 3] > 0)
            dest[fill] = source[fill]
    return result, covered / max(1, np.count_nonzero(used))
