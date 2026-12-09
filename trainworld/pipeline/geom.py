"""The one owner of the pipeline's set operations on shapes: every cut, union and box clip in pipeline/ goes through
here, and checks/gates.mjs refuses a raw shapely call anywhere else in it (T-5795).

What holds for every result: where the operands make it an area (an intersection of two areas, a difference from
an area, a union or clip with one), it is polygons only, so a sliver line GEOS leaves between two polygons never
reaches the next call (T-5657). GEOS's overlay of valid operands is valid, so a Polygon or MultiPolygon it returns is
kept as it is; a collection, a retried call's result and a box clip's (clip_by_rect can leave an area invalid) are
made valid. Lines and points (a boundary cut by an area, the crossings of two lines) come back as GEOS gives them.
When GEOS refuses the operands, they are made valid (T-5606) and asked again, then snapped to a grid of 1 m
(Mollweide metres) or 1e-5 degree for edges that nearly coincide without a shared node (T-3763, T-5609)."""

import shapely
from shapely import make_valid
from shapely.errors import GEOSException

# the result's dimension from the operands' (2 areas, 1 lines, 0 points, -1 an empty collection)
_OPS = {"intersection": (shapely.intersection, min), "difference": (shapely.difference, lambda da, db: da),
        "union": (shapely.union, max), "symmetric_difference": (shapely.symmetric_difference, max)}
_AREAS = ("Polygon", "MultiPolygon")


def _leaves(g):
    """g's single parts, however deep its collections nest."""
    out, todo = [], [g]
    while todo:
        x = todo.pop()
        if x.geom_type.startswith("Multi") or x.geom_type == "GeometryCollection":
            todo.extend(reversed(shapely.get_parts(x)))
        else:
            out.append(x)
    return out


def poly_parts(g):
    """g's non-empty polygons, as a list."""
    return [p for p in _leaves(g) if p.geom_type == "Polygon" and not p.is_empty]


def _grid(gs):
    return 1.0 if max((abs(v) for g in gs for v in g.bounds if v == v), default=0.0) > 360 else 1e-5


def _union(gs):
    try:
        return shapely.union_all(gs)
    except GEOSException:
        return shapely.union_all(gs, grid_size=_grid(gs))


def polygonal(g):
    """g's polygons as one valid shape. An invalid g is made valid one part at a time and the parts unioned:
    make_valid of the whole leaves out the land where two parts overlap (T-5606, T-5609)."""
    if g.geom_type in _AREAS and g.is_valid:
        return g
    parts = [p for x in _leaves(g) for p in poly_parts(make_valid(x))]
    return _union(parts) if parts else shapely.Polygon()


def _kept(g, dim, checked):
    """g as the result of dimension dim; an area checked valid only when `checked` (see the module's docstring)."""
    if dim != 2 or (not checked and g.geom_type in _AREAS):
        return g
    return polygonal(g)


def _valid(g):
    return polygonal(g) if shapely.get_dimensions(g) == 2 else make_valid(g)


def overlay(a, op, b):
    """a op b, op one of "intersection", "difference", "union", "symmetric_difference"; a and b single shapes."""
    f, dim = _OPS[op]
    retried = False
    try:
        out = f(a, b)
    except GEOSException:
        a, b, retried = _valid(a), _valid(b), True
        try:
            out = f(a, b)
        except GEOSException:
            out = f(a, b, grid_size=_grid((a, b)))
    return _kept(out, dim(shapely.get_dimensions(a), shapely.get_dimensions(b)), retried)


def unite(gs, coverage=False):
    """The union of gs (a shape, or a list or array of shapes; None and empty ones count for nothing). coverage: gs
    never overlap, so shapely's faster coverage union may be used (it trusts that, so its result is checked)."""
    retried = coverage
    try:
        out = shapely.coverage_union_all(gs) if coverage else shapely.union_all(gs)
    except GEOSException:
        out, retried = _union([_valid(p) for p in shapely.get_parts(gs) if p is not None and not p.is_empty]), True
    return _kept(out, shapely.get_dimensions(out), retried)


def clip(g, xmin, ymin, xmax, ymax):
    """g (a single shape) within the box: clip_by_rect can leave an area invalid, with lines along the box's edge,
    and a difference with a collection holding lines ran over an hour on Highland (T-903; 3.5 s without them). It can
    also refuse, leaving a 3-point ring (T-897, Baiquan): the box is then cut as any shape."""
    if xmin > xmax or ymin > ymax:
        raise ValueError(f"clip: an inverted box {(xmin, ymin, xmax, ymax)}")
    try:
        out = shapely.clip_by_rect(g, xmin, ymin, xmax, ymax)
    except GEOSException:
        return overlay(g, "intersection", shapely.box(xmin, ymin, xmax, ymax))
    return _kept(out, shapely.get_dimensions(g), True)


def holds(a, pred, b):
    """a.pred(b), for a two-shape predicate such as "intersects". When GEOS refuses, the two are made valid and asked
    again, then snapped to the grid: two valid shapes whose edges nearly coincide without a shared node ("side location
    conflict", T-5609) are refused too."""
    try:
        return getattr(a, pred)(b)
    except GEOSException:
        a, b = _valid(a), _valid(b)
        try:
            return getattr(a, pred)(b)
        except GEOSException:
            grid = _grid((a, b))
            return getattr(shapely.set_precision(a, grid), pred)(shapely.set_precision(b, grid))
