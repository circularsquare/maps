# Splitting big units into parts

How helper1m splits a unit that is too big for a 1M map into parts, and what went wrong the
first times. India (2026-11-02) and Pakistan (2026-11-29) were done this way; their
`scripts/<country>/level4.py` docstrings are the full record. Read this before any new split.

## What she asks for

- A threshold per country: split every unit over N people in the current year (India
  750,000, Pakistan 500,000, Iran 700,000). Parts end up roughly 0.1M to N.
- Parts that are **one piece, compact, and drawn where their people live**. She looks at
  the map: a part in three squares, or a part packed into one corner of a suburb, is wrong
  however good the counts are.
- Parts add up exactly to their unit in every year the country has.

## Order of preference for the parts

1. **Real sub-units with real outlines and counts**: city wards, municipal regions, police
   districts, census tracts (Mumbai's BMC wards, Chennai's zones, Bangladesh's unions).
   These are the only parts with true lines. Look for them first, even when finding them
   is work: city atlases, municipal open data, OSM admin levels below the unit, DataMeet-like
   community maps. Check any outline set against the census units it claims to be.
2. **Real sub-units with counts but no outlines**: place them (by name, number, or a map
   of their centres) and draw Voronoi land around them, clipped to the unit.
3. **Census places only** (villages and towns with counts, no small-area map): the
   India / Pakistan method below.
4. **GHSL alone** (no counts below the unit at all, as Azad Kashmir): equal-people parts
   grown on GHSL 2025 1 km, scaled to the unit's count. Say so in the README.

## The places method (3 above), as Pakistan's level4.py does it

- **Atoms**: villages (placed points), towns (grown on GHSL), and any unplaced rural people
  spread over GHSL cells no town took.
- **Towns grow on GHSL** from their place, all of a unit's at once and fairly (the one
  furthest from its count goes next), into cells of 2,000+ per km2, until their cells hold
  their count (GHSL scaled to the unit's total). Grow through **side neighbours only**, the
  free cell **nearest the town's start** first. A thin cell is taken only as a step to a dense
  one beyond it.
- **A town over the split size is cut into its GHSL cells** (people shared by GHSL, at most
  100,000 per km2) and those cells are grouped into parts.
- **Big "villages" that are really urban** (Karachi's dehs of 100k+): anything over 20,000
  grows on GHSL like a town, after the towns.
- **Land**: each atom's land is the Voronoi cells of its points clipped to the unit. Atoms
  touch when their land shares an edge. A village inside a town's cells, or sharing a placed
  point with another village, has no land of its own and goes with that atom ("hosted").
- **Grouping only joins atoms that touch.** Bisect at the population median by flooding
  from one end of the long axis through touching atoms; a bit cut off from the other half
  joins the first. Merge small parts (under 100,000) into a part they touch. Any leftover
  detached piece goes to the neighbour it shares the longest edge with (land only).
- **Years**: apportion each part's people to the unit's figure by largest remainder so parts
  sum exactly; towns keep their own growth rate where the census gives one.

## Mistakes made, so not to repeat them

- **Grouping by position alone** (bisect by coordinates, merge into the nearest centroid)
  gave 98 of 549 Pakistan parts in pieces; one Karachi part was three separate squares.
  Contiguity has to be built in (the touching rule above), not hoped for.
- **Towns grown corner to corner, densest first** came out as snakes and chains of squares
  touching at a corner.
- **Points with no land.** Villages inside a town, and villages jittered apart at a shared
  circle median, made empty parts and thin wedges that broke apart. Host them instead.
- **A big urban village packed into a point** (Karachi deh of 160k into half a km2): grow it.
- **The density cap dropped people** when every cell was at the cap. The total must be kept.
- **A town in several clusters stopped at the first** (Raiwind, all Lahore MCorp, 1.08M in
  57 cells holding 21% of it by GHSL; her catch). Where a unit is all towns, a big town may
  jump to the nearest free dense cluster. Where there are villages it must not: Jhang MC
  jumped 25 km onto a village cluster.
- **Outlines come from placements, and placements are rough.** Villages heaped at one spot
  (Khanewal: 459k on a strip GHSL puts 31k on), urban dehs pushed onto empty coast by the
  city corporation (Malir), cantonments squeezed by neighbours (Lahore Cantonment 443k on
  168k). 29 of Pakistan's 550 parts are off from GHSL by 100k+ and 60%+. Not fixed: the
  proposed fix is to move 1 km border squares from parts whose land GHSL says holds too many
  to touching neighbours with too few, until each is within about 10%, people unmoved.
  Consider it from the start in a new country.
- **Fixing the one example she pointed at, and reporting it done.** Twice she found the next
  problem herself. Run the checks below over every part and report what they flag, with
  counts, in the same message as the fix.

## Checks before showing her anything

    python helper1m/scripts/split_check.py <country> <level> <year>

It prints parts in pieces (and whether their parent is too), compactness (median about 0.4
is normal for 1 km staircases), each part's count against GHSL on its land, and sizes. Then:

- Totals: parts sum to their unit exactly in every year (the build should assert it).
- Look at a picture of the worst parts by the GHSL gap, over GHSL in grey, before calling
  the split done. Name the worst few to her with numbers, and what you did or didn't do.
- Record the result counts in the country README (parts, size range, pieces, GHSL gap).
