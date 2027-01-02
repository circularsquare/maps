"""Pure array rules for Earth Genome satellite compositing, seam blending and year choice.

Never touches disk or network. All spatial lengths are in metres so the same rule
runs on 80 m overviews, 40 m samples, 20 m high-latitude tiles and 10 m tiles.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

RULE_VERSION = "v1"

# Worldwide linear colour match taking 2022/2023 RGB to 2025-26 (fit on 16 clear cities, T-8741).
TONE_LINE = ((0.94, -4.93), (0.97, -2.46), (1.01, -4.92))
SEA_COLOR = np.array([16.0, 42.0, 56.0], dtype=np.float32)

BLOCK_M = 640.0
T_PATCH = 15.0
T_ABS = -16.0
W_PATCH = 40.0
T_USE = 2.0
T_FEW = 0.08
WASH_BRIGHT = 235.0
WASH_DIFF = 0.05
SNOW_MIN = 160.0
WHITE_CLOUD_LO = 110.0
WHITE_CLOUD_DIFF = 30.0
SEA_BLOCK_FRAC = 0.08
FLAG_SIGMA_M = 400.0
HOLE_DILATE_M = 200.0
HOLE_SIGMA_M = 80.0
BLEND_STRIP_KM = 9.8
PAIR_ALPHA = 0.5
MIN_SCORE_BLOCKS = 200
MIN_EDGE_PAIRS = 8
EDGE_EXCESS_LIMIT = 8.0
COLOR_MED_LIMIT = 2.0
COLOR_P95_LIMIT = 4.0


@dataclass(frozen=True)
class ColorStats:
    """Per-channel median and std of source (a) and target (b) land blocks."""

    med_a: tuple[float, float, float]
    std_a: tuple[float, float, float]
    med_b: tuple[float, float, float]
    std_b: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {
            "med_a": list(self.med_a),
            "std_a": list(self.std_a),
            "med_b": list(self.med_b),
            "std_b": list(self.std_b),
        }

    @classmethod
    def from_dict(cls, d: dict) -> ColorStats:
        return cls(
            med_a=tuple(float(v) for v in d["med_a"]),
            std_a=tuple(float(v) for v in d["std_a"]),
            med_b=tuple(float(v) for v in d["med_b"]),
            std_b=tuple(float(v) for v in d["std_b"]),
        )


@dataclass(frozen=True)
class SquareScore:
    value: float
    patch: float
    green: float
    washed_out: bool
    flagged: np.ndarray  # bool (bh, bw)
    white_cloud: np.ndarray  # bool (bh, bw)
    ok: np.ndarray  # bool (bh, bw)
    stats_23_to_25: ColorStats
    stats_25_to_toned23: ColorStats


def block_px(pixel_m: float) -> int:
    return max(1, round(BLOCK_M / pixel_m))


def block_medians(rgb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-block median RGB and all-valid mask on k x k pixel blocks."""
    h = rgb.shape[0] // k * k
    w = rgb.shape[1] // k * k
    a = np.asarray(rgb[:h, :w], dtype=np.float32)
    b = a.reshape(h // k, k, w // k, k, 3).swapaxes(1, 2).reshape(h // k, w // k, k * k, 3)
    return np.median(b, axis=2), (b.max(axis=3) > 0).all(axis=2)


def sea_blocks(sea: np.ndarray, k: int) -> np.ndarray:
    """True for blocks with more than 8% sea pixels (accepts 0/1, bool, or 0..255)."""
    h = sea.shape[0] // k * k
    w = sea.shape[1] // k * k
    s = np.asarray(sea[:h, :w], dtype=np.float32)
    if s.max() > 1.0:
        s = (s > 0).astype(np.float32)
    return s.reshape(h // k, k, w // k, k).mean(axis=(1, 3)) > SEA_BLOCK_FRAC


def tone(rgb: np.ndarray) -> np.ndarray:
    """Apply the worldwide 2022/2023 -> 2025-26 colour line, preserving zero (no-data) pixels."""
    a = np.asarray(rgb, dtype=np.float32)
    shifted = np.stack([a[..., c] * TONE_LINE[c][0] + TONE_LINE[c][1] for c in range(3)], axis=-1)
    return np.where(a.max(axis=-1, keepdims=True) > 0, np.clip(shifted, 1.0, 255.0), 0.0)


def fit_color_stats(src_samples: np.ndarray, dst_samples: np.ndarray) -> ColorStats:
    a = np.asarray(src_samples, dtype=np.float32)
    b = np.asarray(dst_samples, dtype=np.float32)
    return ColorStats(
        med_a=tuple(float(v) for v in np.median(a, axis=0)),
        std_a=tuple(float(v) for v in a.std(axis=0)),
        med_b=tuple(float(v) for v in np.median(b, axis=0)),
        std_b=tuple(float(v) for v in b.std(axis=0)),
    )


def colour_match(src: np.ndarray, stats: ColorStats | None) -> np.ndarray:
    """Per-channel linear colour match from stats.a to stats.b."""
    a = np.asarray(src, dtype=np.float32)
    if stats is None:
        return a
    med_a = np.array(stats.med_a, dtype=np.float32)
    std_a = np.array(stats.std_a, dtype=np.float32)
    med_b = np.array(stats.med_b, dtype=np.float32)
    std_b = np.array(stats.std_b, dtype=np.float32)
    scale = np.clip(std_b / np.maximum(std_a, 1.0), 0.7, 1.4)
    return np.clip((a - med_a) * scale + med_b, 0.0, 255.0)


def score_square(
    img_25: np.ndarray,
    img_23: np.ndarray,
    sea: np.ndarray,
    pixel_m: float,
    *,
    wash: bool = True,
) -> SquareScore | None:
    """Score 2023 against 2025-26 on 640 m land blocks."""
    k = block_px(pixel_m)
    mn, on_25 = block_medians(img_25, k)
    mr, on_23 = block_medians(img_23, k)
    sb = sea_blocks(sea, k)
    ok = (~sb) & on_25 & on_23
    if int(ok.sum()) < MIN_SCORE_BLOCKS:
        return None

    d = mn[..., 2] - mr[..., 2]
    x = d - float(np.median(d[ok]))
    flagged = ok & (x > T_PATCH) & (d > T_ABS)
    patch = float(flagged[ok].mean())

    def greenness(m: np.ndarray) -> float:
        return float(np.median((m[..., 1] - (m[..., 0] + m[..., 2]) / 2.0)[ok]))

    green = greenness(mr) - greenness(mn)
    val = green + W_PATCH * patch

    # Washed-out desert or snow in 2023: never use 2023, not even to fill holes.
    washed_out = bool(
        wash
        and float((mr.max(axis=2) > WASH_BRIGHT)[ok].mean() - (mn.max(axis=2) > WASH_BRIGHT)[ok].mean())
        >= WASH_DIFF
    )
    if washed_out:
        val = min(val, -20.0)
        patch = 0.0

    lo = mr.min(axis=2)
    hi = mn.min(axis=2)
    white_cloud = ok & (lo > WHITE_CLOUD_LO) & ((lo - hi) > WHITE_CLOUD_DIFF)

    mn_ok = mn[ok]
    mr_ok = mr[ok]
    stats_23_to_25 = fit_color_stats(mr_ok, mn_ok)
    stats_25_to_toned23 = fit_color_stats(mn_ok, tone(mr_ok))

    return SquareScore(
        value=val,
        patch=patch,
        green=green,
        washed_out=washed_out,
        flagged=flagged,
        white_cloud=white_cloud,
        ok=ok,
        stats_23_to_25=stats_23_to_25,
        stats_25_to_toned23=stats_25_to_toned23,
    )


def score_2022_fill(
    img_23: np.ndarray,
    img_22: np.ndarray,
    sea: np.ndarray,
    pixel_m: float,
) -> tuple[np.ndarray, np.ndarray, ColorStats] | None:
    """Flagged hazy blocks of 2023 against 2022, blocks where 2022 is clear of white cloud, and 22->23 colour stats."""
    k = block_px(pixel_m)
    mr, on_23 = block_medians(img_23, k)
    m22, on_22 = block_medians(img_22, k)
    sb = sea_blocks(sea, k)
    ok = (~sb) & on_23 & on_22
    if int(ok.sum()) < MIN_SCORE_BLOCKS:
        return None
    d = mr[..., 2] - m22[..., 2]
    x = d - float(np.median(d[ok]))
    haze_23 = ok & (x > T_PATCH) & (d > T_ABS)
    # 2022 is clear enough to replace a 2023 white cloud when it is not itself bright white cloud.
    clear_22 = on_22 & (m22.min(axis=2) <= WHITE_CLOUD_LO)
    stats_22_to_23 = fit_color_stats(m22[ok], mr[ok])
    return haze_23, clear_22, stats_22_to_23


def soft_block_mask(flag_blocks: np.ndarray, shape: tuple[int, int], pixel_m: float) -> np.ndarray:
    """Upsample a boolean 640 m block mask to pixel shape and soften with a 400 m Gaussian."""
    if not flag_blocks.any():
        return np.zeros(shape, dtype=np.float32)
    k = block_px(pixel_m)
    up = np.kron(flag_blocks.astype(np.float32), np.ones((k, k), dtype=np.float32))
    m = np.zeros(shape, dtype=np.float32)
    hh = min(shape[0], up.shape[0])
    ww = min(shape[1], up.shape[1])
    m[:hh, :ww] = up[:hh, :ww]
    return np.clip(gaussian_filter(m, FLAG_SIGMA_M / pixel_m) * 2.2, 0.0, 1.0)


def soft_hole_mask(hole: np.ndarray, pixel_m: float, *, dilate: bool = True) -> np.ndarray:
    """Soft fill mask around no-data holes, with metre-based dilation and blur."""
    if not hole.any():
        return np.zeros(hole.shape, dtype=np.float32)
    sigma = HOLE_SIGMA_M / pixel_m
    if not dilate:
        return np.clip(gaussian_filter(hole.astype(np.float32), sigma) * 2.0, 0.0, 1.0)
    radius_px = HOLE_DILATE_M / pixel_m
    if radius_px <= 6.0:
        dil = binary_dilation(hole, iterations=max(1, round(radius_px)))
    else:
        dil = distance_transform_edt(~hole) <= radius_px
    return np.clip(gaussian_filter(dil.astype(np.float32), sigma) * 1.6, 0.0, 1.0)


def fill_flags_25(
    sc: SquareScore,
    img_25: np.ndarray,
    pixel_m: float,
    *,
    snow: bool = True,
) -> np.ndarray:
    """Blocks of 2025-26 to fill from 2023 (empty when below 8% or washed out)."""
    if sc.washed_out or sc.patch <= T_FEW:
        return np.zeros_like(sc.flagged)
    if not snow:
        return sc.flagged
    k = block_px(pixel_m)
    mn, _ = block_medians(img_25, k)
    return sc.flagged & (mn.min(axis=2) < SNOW_MIN)


def hole_mask(
    rgb: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
) -> np.ndarray:
    """One definition of a hole: no-data pixel, inside a fetched block, on planned land."""
    h = np.asarray(rgb, dtype=np.float32).max(axis=2) == 0
    if valid_mask is not None:
        h &= np.asarray(valid_mask, dtype=bool)
    if land_mask is not None:
        h &= np.asarray(land_mask, dtype=bool)
    return h


def widened_hole_mask(
    rgb: np.ndarray,
    pixel_m: float,
    *,
    valid_mask: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
    dilate: bool = True,
) -> np.ndarray:
    """Boolean mask of holes widened by 200 m (plus soft blur reach) for choosing fill blocks."""
    h = hole_mask(rgb, valid_mask=valid_mask, land_mask=land_mask)
    if not h.any():
        return h
    if not dilate:
        return soft_hole_mask(h, pixel_m, dilate=False) > 1e-3
    radius_px = (HOLE_DILATE_M + 2.0 * HOLE_SIGMA_M) / pixel_m
    if radius_px <= 6.0:
        return binary_dilation(h, iterations=max(1, round(radius_px)))
    return distance_transform_edt(~h) <= radius_px


def build_fill_masks(
    sc: SquareScore | None,
    img_25: np.ndarray,
    img_23: np.ndarray,
    sea: np.ndarray,
    pixel_m: float,
    use_2023: bool,
    *,
    img_22: np.ndarray | None = None,
    snow: bool = True,
    wc_on: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ColorStats | None]:
    """Build (m25_flag, m23_from_22, m23_from_25, stats_22_to_23) soft fill masks on one grid."""
    shape = img_25.shape[:2]
    z = np.zeros(shape, dtype=np.float32)
    if sc is None:
        return z, z, z, None
    if not use_2023:
        return soft_block_mask(fill_flags_25(sc, img_25, pixel_m, snow=snow), shape, pixel_m), z, z, None
    wc = sc.white_cloud if wc_on else np.zeros_like(sc.white_cloud)
    res22 = score_2022_fill(img_23, img_22, sea, pixel_m) if img_22 is not None else None
    if res22 is not None:
        haze_23, clear_22, st22 = res22
        return z, soft_block_mask(haze_23 | (wc & clear_22), shape, pixel_m), soft_block_mask(wc & (~clear_22), shape, pixel_m), st22
    return z, z, soft_block_mask(wc, shape, pixel_m), None


def compose_overview(
    sc: SquareScore | None,
    img_25: np.ndarray,
    img_23: np.ndarray,
    sea: np.ndarray,
    pixel_m: float,
    use_2023: bool,
    *,
    img_22: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
    dilate_holes: bool = True,
    snow: bool = True,
    wc_on: bool = True,
) -> np.ndarray:
    """Build fill masks and composite one overview square in a single call."""
    m25, m23_22, m23_25, st22 = build_fill_masks(sc, img_25, img_23, sea, pixel_m, use_2023, img_22=img_22, snow=snow, wc_on=wc_on)
    return compose_square(
        img_25, img_23, use_2023, img_22=img_22, mask_25_flag=m25, mask_23_from_22=m23_22, mask_23_from_25=m23_25,
        stats_23_to_25=sc.stats_23_to_25 if sc else None, stats_22_to_23=st22,
        stats_25_to_toned23=sc.stats_25_to_toned23 if (sc and wc_on) else None,
        washed_out=sc.washed_out if sc else False, pixel_m=pixel_m, dilate_holes=dilate_holes, land_mask=land_mask,
    )


def compose_square(
    img_25: np.ndarray,
    img_23: np.ndarray,
    use_2023: bool,
    *,
    img_22: np.ndarray | None = None,
    mask_25_flag: np.ndarray | None = None,
    mask_23_from_22: np.ndarray | None = None,
    mask_23_from_25: np.ndarray | None = None,
    stats_23_to_25: ColorStats | None = None,
    stats_22_to_23: ColorStats | None = None,
    stats_25_to_toned23: ColorStats | None = None,
    washed_out: bool = False,
    pixel_m: float = 10.0,
    dilate_holes: bool = True,
    valid_mask: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
    fill_valid_23: np.ndarray | None = None,
    fill_valid_22: np.ndarray | None = None,
    fill_valid_25: np.ndarray | None = None,
) -> np.ndarray:
    """Composite one square on any pixel grid using precomputed soft block masks and colour stats.

    Holes are defined via hole_mask (no-data, inside fetched blocks, on planned land).
    Fill pixels outside fetched blocks (fill_valid_* == False) are never used or mixed in.
    """
    n25 = np.asarray(img_25, dtype=np.float32)
    r23 = np.asarray(img_23, dtype=np.float32)
    shape = n25.shape[:2]

    def _fill_ok(src: np.ndarray, fval: np.ndarray | None) -> np.ndarray:
        ok = src.max(axis=2, keepdims=True) > 0
        if fval is not None:
            ok &= np.asarray(fval, dtype=bool)[..., None]
        return ok

    if not use_2023:
        if washed_out:
            return n25.copy()
        base_m = np.zeros(shape, dtype=np.float32) if mask_25_flag is None else np.asarray(mask_25_flag, dtype=np.float32)
        hole_m = soft_hole_mask(hole_mask(n25, valid_mask=valid_mask, land_mask=land_mask), pixel_m, dilate=dilate_holes)
        m = np.maximum(base_m, hole_m)[..., None] * _fill_ok(r23, fill_valid_23)
        return n25 * (1.0 - m) + colour_match(r23, stats_23_to_25) * m

    out = r23.copy()
    hole = hole_mask(r23, valid_mask=valid_mask, land_mask=land_mask)
    if img_22 is not None:
        r22 = np.asarray(img_22, dtype=np.float32)
        has_22 = _fill_ok(r22, fill_valid_22)
        m22_flag = np.zeros(shape, dtype=np.float32) if mask_23_from_22 is None else np.asarray(mask_23_from_22, dtype=np.float32)
        m22_hole = soft_hole_mask(hole, pixel_m, dilate=dilate_holes)
        m22 = np.maximum(m22_flag, m22_hole)[..., None] * has_22
        out = out * (1.0 - m22) + colour_match(r22, stats_22_to_23) * m22
        hole = hole & (~has_22[..., 0])

    toned = tone(out)
    m25_flag = np.zeros(shape, dtype=np.float32) if mask_23_from_25 is None else np.asarray(mask_23_from_25, dtype=np.float32)
    m25_hole = soft_hole_mask(hole, pixel_m, dilate=dilate_holes)
    m25 = np.maximum(m25_flag, m25_hole)[..., None] * _fill_ok(n25, fill_valid_25)
    fill_25 = colour_match(n25, stats_25_to_toned23) if stats_25_to_toned23 is not None else n25
    return toned * (1.0 - m25) + fill_25 * m25


def edge_distance_km(shape: tuple[int, int], res_x_m: float, res_y_m: float | None = None) -> np.ndarray:
    """Distance in km from each pixel centre to the square's nearest edge."""
    h, w = shape
    rx = abs(res_x_m) / 1000.0
    ry = abs(res_x_m if res_y_m is None else res_y_m) / 1000.0
    y, x = np.mgrid[0:h, 0:w]
    return np.minimum(np.minimum(x + 0.5, w - x - 0.5) * rx, np.minimum(y + 0.5, h - y - 0.5) * ry).astype(np.float32)


def smoothstep(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def blend_weights(
    edge_maps: list[np.ndarray],
    strip_km: float = BLEND_STRIP_KM,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized blend weights (N, H, W) and valid mask (H, W) from per-square edge-distance maps."""
    n = len(edge_maps)
    if n == 0:
        raise ValueError("blend_weights requires at least one layer")
    edges = np.stack([np.asarray(e, dtype=np.float32) for e in edge_maps], axis=0)
    weights = np.zeros_like(edges)
    for i in range(n):
        other = np.max(np.delete(edges, i, axis=0), axis=0) if n > 1 else np.zeros_like(edges[0])
        if strip_km <= 0:
            w = (edges[i] >= other).astype(np.float32)
        else:
            w = smoothstep(0.5 + 0.5 * (edges[i] - other) / strip_km)
        w[edges[i] <= 0] = 0.0
        weights[i] = w
    w_sum = weights.sum(axis=0)
    valid = w_sum > 0
    weights /= np.maximum(w_sum, 1e-6)
    return weights, valid


def blend_squares(
    layers: list[tuple[np.ndarray, np.ndarray]],
    strip_km: float = BLEND_STRIP_KM,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend overlapping squares across their shared strip.

    Each layer is (rgb (H, W, 3), edge_km (H, W)) where edge_km is 0 on dead pixels.
    Returns (rgb (H, W, 3), valid (H, W) bool).
    """
    if not layers:
        raise ValueError("blend_squares requires at least one layer")
    weights, valid = blend_weights([e for _, e in layers], strip_km=strip_km)
    out = np.zeros_like(layers[0][0], dtype=np.float32)
    for i, (rgb, _) in enumerate(layers):
        out += np.asarray(rgb, dtype=np.float32) * weights[i][..., None]
    return out, valid


def assignment_cost(
    assignment: dict[str, bool],
    scores: dict[str, float],
    edge_steps: dict[tuple[str, str], dict[tuple[bool, bool], float]],
    alpha: float = PAIR_ALPHA,
) -> float:
    unary = sum(max(0.0, (T_USE - scores[c]) if assignment[c] else (scores[c] - T_USE)) for c in scores)
    pair = sum(steps[assignment[a], assignment[b]] for (a, b), steps in edge_steps.items())
    return unary + alpha * pair


def choose_years(
    scores: dict[str, float],
    edge_steps: dict[tuple[str, str], dict[tuple[bool, bool], float]],
    *,
    alpha: float = PAIR_ALPHA,
    locked_25: set[str] | frozenset[str] = frozenset(),
) -> dict[str, bool]:
    """Joint year choice: start from own scores, flip 1 square or 2 neighbours while total cost falls."""
    m = {c: (scores[c] > T_USE and c not in locked_25) for c in scores}
    adj: dict[str, list[tuple[str, dict[tuple[bool, bool], float], bool]]] = {c: [] for c in scores}
    edges: list[tuple[str, str]] = []
    for (a, b), steps in edge_steps.items():
        if a in scores and b in scores:
            adj[a].append((b, steps, True))
            adj[b].append((a, steps, False))
            edges.append((a, b))

    def unary(c: str, val: bool) -> float:
        return max(0.0, (T_USE - scores[c]) if val else (scores[c] - T_USE))

    def flip_delta(c: str) -> float:
        old = m[c]
        new = not old
        d = unary(c, new) - unary(c, old)
        for nb, steps, is_first in adj[c]:
            if is_first:
                d += alpha * (steps[new, m[nb]] - steps[old, m[nb]])
            else:
                d += alpha * (steps[m[nb], new] - steps[m[nb], old])
        return d

    def pair_flip_delta(a: str, b: str) -> float:
        oa, ob = m[a], m[b]
        na, nb = not oa, not ob
        d = (unary(a, na) - unary(a, oa)) + (unary(b, nb) - unary(b, ob))
        for n1, steps, is_first in adj[a]:
            if n1 == b:
                if is_first:
                    d += alpha * (steps[na, nb] - steps[oa, ob])
                else:
                    d += alpha * (steps[nb, na] - steps[ob, oa])
            else:
                if is_first:
                    d += alpha * (steps[na, m[n1]] - steps[oa, m[n1]])
                else:
                    d += alpha * (steps[m[n1], na] - steps[m[n1], oa])
        for n2, steps, is_first in adj[b]:
            if n2 == a:
                continue
            if is_first:
                d += alpha * (steps[nb, m[n2]] - steps[ob, m[n2]])
            else:
                d += alpha * (steps[m[n2], nb] - steps[m[n2], ob])
        return d

    codes = sorted(scores)
    while True:
        improved = False
        for c in codes:
            if c in locked_25:
                continue
            if flip_delta(c) < -1e-9:
                m[c] = not m[c]
                improved = True
        for a, b in edges:
            if a in locked_25 or b in locked_25:
                continue
            if pair_flip_delta(a, b) < -1e-9:
                m[a] = not m[a]
                m[b] = not m[b]
                improved = True
        if not improved:
            # Also try flipping any unlocked same-label connected island (handles 3+ square clusters).
            seen: set[str] = set()
            for c in codes:
                if c in seen or c in locked_25:
                    continue
                lbl = m[c]
                comp: list[str] = []
                stack = [c]
                seen.add(c)
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for nb, _, _ in adj[u]:
                        if nb not in seen and nb not in locked_25 and m[nb] == lbl:
                            seen.add(nb)
                            stack.append(nb)
                if len(comp) < 3:
                    continue
                comp_set = set(comp)
                new_lbl = not lbl
                d = sum(unary(u, new_lbl) - unary(u, lbl) for u in comp)
                for u in comp:
                    for nb, steps, is_first in adj[u]:
                        if nb in comp_set:
                            if u < nb:
                                d += alpha * (steps[new_lbl, new_lbl] - steps[lbl, lbl])
                        elif is_first:
                            d += alpha * (steps[new_lbl, m[nb]] - steps[lbl, m[nb]])
                        else:
                            d += alpha * (steps[m[nb], new_lbl] - steps[m[nb], lbl])
                if d < -1e-9:
                    for u in comp:
                        m[u] = new_lbl
                    improved = True
                    break
        if not improved:
            break
    return m


def choose_years_exact(
    scores: dict[str, float],
    edge_steps: dict[tuple[str, str], dict[tuple[bool, bool], float]],
    *,
    alpha: float = PAIR_ALPHA,
    locked_25: set[str] | frozenset[str] = frozenset(),
) -> dict[str, bool]:
    """Brute-force exact optimum for small groups (used in tests to verify choose_years)."""
    codes = sorted(scores)
    best_cost = None
    best_m: dict[str, bool] = {}
    choices = [(False,) if c in locked_25 else (False, True) for c in codes]
    for lab in itertools.product(*choices):
        m = dict(zip(codes, lab))
        cost = assignment_cost(m, scores, edge_steps, alpha=alpha)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_m = m
    return best_m


def edge_jump_median(img: np.ndarray, sea: np.ndarray, k: int, pos: int, axis: int) -> float | None:
    """Median 640 m block colour jump across a line at block index pos (axis=0 horizontal, 1 vertical)."""
    med, valid = block_medians(img, k)
    sb = sea_blocks(sea, k)
    ok = (~sb) & valid
    if axis == 0:
        if pos <= 0 or pos >= med.shape[0]:
            return None
        both = ok[pos - 1] & ok[pos]
        if int(both.sum()) == 0:
            return None
        diffs = np.abs(med[pos - 1, both] - med[pos, both]).max(axis=1)
    else:
        if pos <= 0 or pos >= med.shape[1]:
            return None
        both = ok[:, pos - 1] & ok[:, pos]
        if int(both.sum()) == 0:
            return None
        diffs = np.abs(med[both, pos - 1] - med[both, pos]).max(axis=1)
    return float(np.median(diffs))


def expected_edge_pairs(
    plan_sea: np.ndarray,
    k: int,
    pos: int,
    axis: int,
    window: int = 4,
) -> int:
    """Count planned land block pairs across pos that have at least one nearby pair in the same row/column."""
    ok = ~sea_blocks(plan_sea, k)
    if axis == 0:
        ok = ok.T
    if pos <= 0 or pos >= ok.shape[1]:
        return 0
    rows = np.nonzero(ok[:, pos - 1] & ok[:, pos])[0]
    offsets = (*range(-window, 0), *range(1, window + 1))
    return sum(
        1 for r in rows
        if any(1 <= (p2 := pos + d) < ok.shape[1] and ok[r, p2 - 1] and ok[r, p2] for d in offsets)
    )


def edge_jump_excess_with_count(
    img: np.ndarray,
    sea: np.ndarray,
    k: int,
    pos: int,
    axis: int,
    window: int = 4,
) -> tuple[float | None, int]:
    """Median excess of 640 m block jump at pos over nearby pairs in the same row (axis=1) or column (axis=0), plus pair count."""
    med, valid = block_medians(img, k)
    ok = (~sea_blocks(sea, k)) & valid
    if axis == 0:
        med, ok = med.transpose(1, 0, 2), ok.T
    if pos <= 0 or pos >= med.shape[1]:
        return None, 0
    rows = np.nonzero(ok[:, pos - 1] & ok[:, pos])[0]
    if len(rows) == 0:
        return None, 0
    excesses: list[float] = []
    offsets = (*range(-window, 0), *range(1, window + 1))
    for r in rows:
        e_diff = float(np.abs(med[r, pos] - med[r, pos - 1]).max())
        near = [
            float(np.abs(med[r, p2] - med[r, p2 - 1]).max())
            for d in offsets
            if 1 <= (p2 := pos + d) < med.shape[1] and ok[r, p2 - 1] and ok[r, p2]
        ]
        if near:
            excesses.append(e_diff - float(np.median(near)))
    return (float(np.median(excesses)), len(excesses)) if excesses else (None, 0)


def edge_jump_excess(
    img: np.ndarray,
    sea: np.ndarray,
    k: int,
    pos: int,
    axis: int,
    window: int = 4,
) -> float | None:
    return edge_jump_excess_with_count(img, sea, k, pos, axis, window=window)[0]


def compare_block_means(
    ours: np.ndarray,
    expected: np.ndarray,
    sea: np.ndarray,
    k: int,
) -> tuple[float, float, int]:
    """Compare 640 m land-block means of ours vs expected (linear across 10 m -> 80 m averaging)."""
    h, w = (ours.shape[0] // k) * k, (ours.shape[1] // k) * k
    a = np.asarray(ours[:h, :w], dtype=np.float32)
    b = np.asarray(expected[:h, :w], dtype=np.float32)
    ma = a.reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))
    mb = b.reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))
    va = (a.max(axis=2) > 0).reshape(h // k, k, w // k, k).all(axis=(1, 3))
    vb = (b.max(axis=2) > 0).reshape(h // k, k, w // k, k).all(axis=(1, 3))
    ok = (~sea_blocks(sea, k)) & va & vb
    n = int(ok.sum())
    if n == 0:
        return 0.0, 0.0, 0
    d = np.abs(ma[ok] - mb[ok]).max(axis=1)
    return float(np.median(d)), float(np.percentile(d, 95)), n


def compare_block_medians(
    ours: np.ndarray,
    accepted: np.ndarray,
    ref_webp: np.ndarray,
    sea: np.ndarray,
    k: int,
) -> tuple[float, float, float, float]:
    """Compare 640 m land-block medians of ours vs accepted against accepted's WebP roundtrip shift."""
    acc_f = np.asarray(accepted, dtype=np.float32)
    m_o, ok_o = block_medians(ours, k)
    m_a, ok_a = block_medians(acc_f, k)
    m_w, ok_w = block_medians(ref_webp, k)
    ok = (~sea_blocks(sea, k)) & ok_o & ok_a & ok_w
    if not ok.any():
        return 0.0, 0.0, 0.0, 0.0
    do, dw = np.abs(m_o[ok] - m_a[ok]).max(axis=1), np.abs(m_w[ok] - m_a[ok]).max(axis=1)
    return float(np.median(do)), float(np.median(dw)), float(np.percentile(do, 95)), float(np.percentile(dw, 95))


def downsample_rgba_2x(rgba: np.ndarray) -> np.ndarray:
    """Premultiplied-alpha 2x box downsample with rounding (no truncation darkening)."""
    h, w, _ = rgba.shape
    a = rgba.astype(np.float32)
    alpha = a[..., 3:4] / 255.0
    rgb_pre = (a[..., :3] * alpha).reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    alpha_d = alpha.reshape(h // 2, 2, w // 2, 2, 1).mean(axis=(1, 3))
    rgb_out = np.where(alpha_d > 1e-5, rgb_pre / np.maximum(alpha_d, 1e-5), 0.0)
    return np.rint(np.concatenate([np.clip(rgb_out, 0, 255), np.clip(alpha_d * 255.0, 0, 255)], axis=-1)).astype(np.uint8)


def composite_over_sea(rgba: np.ndarray) -> np.ndarray:
    """Composite RGBA tiles over SEA_COLOR for checks and review sheets."""
    out = rgba[..., :3].astype(np.float32)
    a = rgba[..., 3:4].astype(np.float32)
    a *= 1.0 / 255.0
    out *= a
    np.subtract(1.0, a, out=a)
    out += SEA_COLOR * a
    np.clip(out, 0.0, 255.0, out=out)
    return np.rint(out).astype(np.uint8)
