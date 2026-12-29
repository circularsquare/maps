"""Proxy jobs in dense centres and their placement on existing packs (docs/country-data.md, Jobs)."""
import h3
import numpy as np

DENSITY_RULE = "OSM places weighted by 1 + nearby jobs per km2 / 10000"


def nearby_jobs(points, jobs, sites):
    """Jobs per km², Gaussian sigma 2 km. Bin sources by km and truncate at three sigma."""
    from scipy.spatial import cKDTree
    centres, ix = np.unique(np.rint(points), axis=0, return_inverse=True)
    mass = np.bincount(ix.ravel(), jobs)
    tree = cKDTree(centres)
    density = np.empty(len(sites))
    for i in range(0, len(sites), 20000):
        block = sites[i:i + 20000]
        weights = cKDTree(block).sparse_distance_matrix(tree, 6, output_type="coo_matrix")
        weights.data = np.exp(-weights.data ** 2 / 8) / (8 * np.pi)
        density[i:i + len(block)] = weights @ mass
    return density


def job_xy(lat, lon, origin):
    from build_city import R_EARTH
    x = np.radians(lon - origin[0]) * np.cos(np.radians(origin[1]))
    return R_EARTH * np.column_stack((x, np.radians(lat - origin[1])))


def proxy_source(header):
    return next((s for s in header.get("sources", []) if s.get("what") == "jobs"
                 and s["name"].startswith("tier 0 proxy")), None)


def needs_jobs(header):
    source = proxy_source(header)
    return source is not None and DENSITY_RULE not in source["name"]


def signal_targets(header, a, sig, sites, points):
    """A merged parent can span zones and a sparse child can join a different parent."""
    from read_pack import grid_square, zone_side
    sx, sy = grid_square(header["gravity"], *sites.T)
    by_square = {}
    for z, side in enumerate(zone_side(a, header["zones"])):
        for dx in range(side):
            for dy in range(side):
                by_square.setdefault((int(a["zone_gx"][z]) + dx, int(a["zone_gy"][z]) + dy), []).append(z)
    cells = {}
    pos = {}
    for i, (c, z) in enumerate(zip(a["h3"], a["zone"])):
        cells.setdefault(int(z), []).append(i)
        pos[int(c), int(z)] = i
    to = np.full(len(sites), -1)
    for i, (c, x, y) in enumerate(zip(sig["h3"], sx, sy)):
        zones = by_square.get((x, y), ())
        if not zones:
            continue
        for key in (int(c), h3.str_to_int(h3.cell_to_parent(h3.int_to_str(int(c)), 8))):
            match = [pos[key, z] for z in zones if (key, z) in pos]
            if match:
                break
        if not match:
            match = [j for z in zones for j in cells.get(z, ())]
        if match:
            to[i] = match[0] if len(match) == 1 else match[np.argmin(np.sum((points[match] - sites[i]) ** 2, axis=1))]
    return to
