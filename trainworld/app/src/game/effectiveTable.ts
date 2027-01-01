// Written by sim/src/demand/kernel/effective_table.rs from the demand rules and the trains' speeds. Update with
// agent_cargo.py test --demand write_effective_table --ignored (`effective_table_file_is_current` fails while it is stale).

/** What a real minute, or a thing with no minutes of its own, counts as. */
export const COUNTS = {
  walk: 1.5,
  walkWhole: 1.5,
  walkBetween: 1.39,
  bus: 1.1,
  drive: 1.33,
  boarding: 2,
  disembarking: 2,
  cableBoarding: 1,
  cableDisembarking: 1,
  stopBoarding: 0,
  stopDisembarking: 0,
  changing: 2,
  changingInBuilding: 1,
  changingAcrossIsland: 0,
  space: 7,
  carUsd: 2.1,
  carUsdPerKm: 0.1365,
  carMinPerUsd: 3,
} as const;

/** What a minute riding counts as by load, every `step` of the rated load from 0 to the most the vehicle holds (`max` for a train
 * or bus); `train` is the metro's, tram's and ferry's too. */
export const RIDING = {
  step: 0.05, max: 1.5,
  train: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.194, 1.444, 1.75, 2.111, 2.528, 3, 3.528, 4.111, 4.75, 5.444, 6.194, 7, 7.861, 8.778, 9.75, 10.778],
  bus: [1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.314, 1.589, 1.925, 2.322, 2.781, 3.3, 3.881, 4.522, 5.225, 5.989, 6.814, 7.7, 8.647],
  cable: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
} as const;

/** How people choose: `Params`' `beta`, `damp_min`, `ratio_fade_*`, `walk_tier`, `walk_tier_m`, `WALK_REACH_KM`, and
 * `band`'s scale up to each of `bandKm` and past the last; `longBand` between cities, softened past `longSoftMin` (`rel_tmax`) of the car's minutes. */
export const CHOICE = {
  beta: 0.1, dampMin: 60, fade: [3, 4], neverWalk: 0.1, neverWalkKm: 0.8, walkReachKm: 10,
  bandKm: [3, 7, 12], bands: [0.678, 0.5, 0.374, 0.29], longBand: 0.333, longSoftMin: 60,
} as const;

/** Minutes a straight km on foot; a bus's minutes a km and at each stop. */
export const WALK_MIN_PER_KM = 13;
export const BUS_MIN_PER_KM = 2.4;
export const BUS_STOP_MIN = 0.467;

/** Road km over a straight km in town. */
export const ROAD_DETOUR = 1.3;

/** The example trips' drives in town: km in a straight line, minutes at the wheel, and what parking counts as where it isn't
 * free, the share of people it is free for, and parking at home. */
export const DRIVES = {
  errand: { km: 1, min: 3.021, paidMin: 7.252, free: 0.622, homeMin: 9.337 },
  commute: { km: 6.6, min: 19.648, paidMin: 35.792, free: 0.197, homeMin: 9.337 },
  friends: { km: 23.4, min: 35.698, paidMin: 0, free: 0.734, homeMin: 9.337 },
} as const;

/** The example trips' rides: km of line, the stretches between stops, minutes aboard. */
export const RIDES = {
  metro: { km: 7.2, stretches: 10, min: 12.792 },
  train: { km: 25, stretches: 6, min: 17.954 },
  tram: { km: 7.5, stretches: 15, min: 18.898 },
  hsr: { km: 540, stretches: 2, min: 107.318 },
} as const;

/** The plot's points are evenly spaced on a log axis over these km: the drive to the city center, and the time aboard
 * on `FAR_DETOUR` times the distance. */
export const NEAR_KM = [0.4, 25] as const;
export const FAR_KM = [48, 2000] as const;
export const FAR_DETOUR = 1.067;
export const NEAR_DRIVE_MIN = [1.396, 1.496, 1.602, 1.717, 1.839, 1.97, 2.111, 2.262, 2.423, 2.596, 2.781, 2.98, 3.192, 3.42, 3.664, 3.925, 4.205, 4.505, 4.827, 5.171, 5.54, 5.936, 6.359, 6.813, 7.299, 7.82, 8.378, 8.975, 9.616, 10.302, 10.955, 11.525, 12.137, 12.792, 13.493, 14.245, 15.05, 15.913, 16.837, 17.828, 18.889, 20.025, 21.243, 22.548, 23.946, 25.443, 27.047, 28.766, 30.607, 32.58, 34.694, 36.958, 39.384, 41.897, 42.678, 43.514, 44.41, 45.37, 46.399, 47.501, 48.682] as const;
export const FAR_RIDE_MIN = {
  intercity: [20.19, 21.422, 22.732, 24.184, 25.799, 27.518, 29.347, 31.293, 33.364, 35.568, 37.913, 40.409, 43.065, 45.891, 48.898, 52.098, 55.504, 59.128, 62.984, 67.087, 71.454, 76.101, 81.046, 86.308, 91.907, 97.866, 104.206, 110.954, 118.134, 125.774, 133.905, 142.557, 151.764, 161.561, 171.987, 183.081, 194.887, 207.45, 220.819, 235.046, 250.184, 266.294, 283.436, 301.679, 321.091, 341.748, 363.73, 387.121, 412.013, 438.502, 466.689, 496.684, 528.603, 562.568, 598.712, 637.175, 678.104, 721.657, 768.005, 817.324, 869.807],
  hsr: [12.137, 12.753, 13.408, 14.106, 14.848, 15.637, 16.478, 17.372, 18.324, 19.336, 20.414, 21.561, 22.781, 24.08, 25.461, 26.932, 28.497, 30.162, 31.934, 33.819, 35.826, 37.961, 40.233, 42.651, 45.223, 47.961, 50.985, 54.319, 57.867, 61.643, 65.66, 69.935, 74.485, 79.326, 84.478, 89.96, 95.793, 102.001, 108.607, 115.637, 123.117, 131.077, 139.548, 148.562, 158.154, 168.361, 179.223, 190.782, 203.081, 216.17, 230.098, 244.919, 260.691, 277.475, 295.335, 314.34, 334.564, 356.085, 378.986, 403.357, 429.29],
  maglev: [9.048, 9.377, 9.726, 10.098, 10.494, 10.915, 11.364, 11.84, 12.348, 12.888, 13.463, 14.074, 14.725, 15.418, 16.155, 16.939, 17.774, 18.662, 19.607, 20.612, 21.682, 22.821, 24.033, 25.322, 26.695, 28.155, 29.878, 31.891, 34.032, 36.311, 38.736, 41.317, 44.063, 46.985, 50.094, 53.403, 56.924, 60.671, 64.659, 68.902, 73.417, 78.222, 83.335, 88.775, 94.565, 100.726, 107.283, 114.259, 121.683, 129.584, 137.991, 146.937, 156.457, 166.587, 177.367, 188.839, 201.046, 214.036, 227.86, 242.569, 258.223],
} as const;
