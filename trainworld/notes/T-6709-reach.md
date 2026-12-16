# T-6709 reach: China's first reach test (12-16, fit-cn)

## Jiangsu at 8 km (section 2 of T-6709-plan.md)

The Korea sweep exactly (artifacts/trainworld/scratch/t6293/cn/: sweep.py a copy with claim name fitcn, units_cn.py,
mean_cn.py, live_cn.py; joint_gravity and trip_bands built from the main tree's sim/ into cn/target, deleted after; 2
cores claimed in the world pool). Set cnjs: intercity.solve_units' unit sha-cn-jiangsu, 41 packs (sha suz nan chz hua
xuz yac nat zha wuj cau dot juo qic sce sya txi xgh dny syn byi rua pzh gnx hba tiy hbb lsu sgx hio hja pxx goh goo jaw
rud fnx jnd bnh sbe xyc, 112.2M people), 98 packs within 150 km held at live factors. Settled in 27 steps (0.40% max
column change, under the 0.5% tolerance), solve 12.6 min on one thread after a 3.0 min build, 16 min in all. Outputs:
cn/root_cnjs_8 (numbers.json, report.json, solve.log, bands.json; pack links deleted).

| Jiangsu set | between /100 | far | trips | commute share under 5 km |
|---|---|---|---|---|
| live (today's curve) | 6.19 | 0.212 | 2.80 | 0.398 |
| 8 km | 6.09 | 0.197 | 2.80 | 0.413 |

Between hardly moves (-1.6%), far falls 7%. No census figure checks between in China.

Mean one-way commute from trip_bands' bands (mean_cn.py, assumed band means, bounds from every band at its lower or
upper edge; route about 1.3 times straight):

| | straight km | bounds | route km, about |
|---|---|---|---|
| all 41 packs at 8 km | 10.2 | 6.8-15.2 | 13.2 |
| all 41 packs live | 13.2 | 8.8-20.0 | 17.1 |
| sha at 8 km | 9.5 | 6.4-14.0 | 12.3 |
| sha live | 12.1 | 8.1-18.1 | 15.7 |

CAUPD-Baidu 9.8 km for Shanghai (2024): home to work from phone locations, so most likely straight-line (T-291.md).
sha at 8 km, 9.5 km, is within 3% of it; live is 23% over. sha is the whole 24.9M pack, a rough stand-in for the
central city. If 9.8 were route distance the 8 km result (12.3) would be 25% over it and ask for about 6 km.

## Second reach by the plan's rule

Line from the long-commuter floor (mean about 1 km at 0 km) through the 8 km point, meeting 9.8 km: with sha's 9.5 it
meets at 8.3 km; with all 41 packs' 10.2 at 7.7 km. Both are within 0.4 km of 8 and well inside the bounds of the
band-midpoint estimate (+-30%), above the 5 km floor. **8 km stands; no second run.**
