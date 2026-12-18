"""How many people a countryside zone must hold and may grow to (T-6927, docs/zones.md 2)."""
import collections

# Anita, 2026-12-17: the floor falls with the zone's own land: 1.5M at none, 1M at a third of Lebanon's 10,450 km2,
# 0.8M at Lebanon's, 0.5M at 5x, 0.4M at 25x. This curve fits each within 4%:
# floor(km2) = base + span / (1 + km2 / scale) ** power. The cap is CAP_RATIO times the floor of the joined land.
CURVE = (324_000, 1_176_000, 2_579.0, 0.601)
CAP_RATIO = 3
DEAD_KEEP = 0.8            # a unit under the density floor holding this share of a flat zone floor is a zone anyway (T-903: Bergen)
DEAD_KEEP_CURVE = 400_000  # the same in people on the curve (the old 0.8 x 0.5M, so no land moves in or out of dead space)

# `floor(km2)` and `cap(km2)` of a zone's land; `keep`: the people that keep a unit under the density floor a zone
ZoneSize = collections.namedtuple("ZoneSize", "floor cap keep")


def zone_size(rule):
    """The one owner of zone size. A rule with its own `floor` and `cap` (China, Taiwan, India) is flat; every
    other country takes the land curve."""
    if "floor" in rule:
        floor, cap = rule["floor"], rule["cap"]
        return ZoneSize(lambda km2: floor, lambda km2: cap, DEAD_KEEP * floor)
    base, span, scale, power = CURVE

    def floor_of(km2):
        return base + span / (1 + km2 / scale) ** power
    return ZoneSize(floor_of, lambda km2: CAP_RATIO * floor_of(km2), DEAD_KEEP_CURVE)
