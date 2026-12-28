// Generated from params.rs by app_tables.rs. Update with agent_cargo.py test write_track_specs --ignored.

export const TRACK_SPECS = {
  regular: { id: 0, name: "regular", family: 0, joinGroup: 0, lowestLevel: -30, vCapKmh: 160, minRadius: 25,
    priceScale: 1, levelMult: [2.8, 2.4, 2.0, 1.6, 1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], terrain: 1, water: 1, upkeep: 1, upkeepCut: 0,
    platform: [60, 400], quoteRows: [2, 1] },
  highSpeed: { id: 1, name: "highSpeed", family: 0, joinGroup: 0, lowestLevel: -30, vCapKmh: 320, minRadius: 50,
    priceScale: 1.5, levelMult: [2.7999999999999994, 2.4, 2.0, 1.6000000000000003, 1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], terrain: 1, water: 1, upkeep: 1.5, upkeepCut: 0,
    platform: [60, 400], quoteRows: [3, 6] },
  streetTram: { id: 2, name: "streetTram", family: 1, joinGroup: 0, lowestLevel: -30, vCapKmh: 60, minRadius: 18,
    priceScale: 1, levelMult: [2.4, 2.0, 1.6, 1.2, 0.6, 0.1, 0.6, 1.1, 1.6, 2.1, 2.6], terrain: 0.25, water: 0.5, upkeep: 0.6, upkeepCut: 0,
    platform: [20, 80], quoteRows: [5, 8] },
  tram: { id: 3, name: "tram", family: 1, joinGroup: 0, lowestLevel: -30, vCapKmh: 75, minRadius: 18,
    priceScale: 1, levelMult: [2.4, 2.0, 1.6, 1.2, 0.6, 0.5, 0.6, 1.1, 1.6, 2.1, 2.6], terrain: 0.25, water: 1, upkeep: 1, upkeepCut: 0,
    platform: [20, 80], quoteRows: [4, 7] },
  busway: { id: 4, name: "busway", family: 2, joinGroup: 1, lowestLevel: -30, vCapKmh: 60, minRadius: 12,
    priceScale: 1, levelMult: [1.5999999999999999, 1.3333333333333333, 1.0666666666666667, 0.7999999999999999, 0.39999999999999997, 0.3333333333333333, 0.39999999999999997, 0.7333333333333334, 1.0666666666666667, 1.4, 1.7333333333333334], terrain: 0.25, water: 1, upkeep: 1, upkeepCut: 0,
    platform: [20, 80], quoteRows: [9, 9] },
  monorail: { id: 5, name: "monorail", family: 3, joinGroup: 2, lowestLevel: 0, vCapKmh: 80, minRadius: 30,
    priceScale: 1, levelMult: [2.0999999999999996, 1.7999999999999998, 1.5, 1.2000000000000002, 0.75, 0.6, 0.75, 1.125, 1.5, 1.875, 2.25], terrain: 0.5, water: 1, upkeep: 1, upkeepCut: 0,
    platform: [40, 120], quoteRows: [10, 13] },
  rubberTyred: { id: 6, name: "rubberTyred", family: 4, joinGroup: 3, lowestLevel: -30, vCapKmh: 80, minRadius: 25,
    priceScale: 1, levelMult: [2.8, 2.4, 2.0, 1.6, 1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], terrain: 1, water: 1, upkeep: 1, upkeepCut: 0,
    platform: [40, 200], quoteRows: [11, 14] },
  cable: { id: 7, name: "cable", family: 5, joinGroup: 4, lowestLevel: 1, vCapKmh: 21.6, minRadius: 12,
    priceScale: 1, levelMult: [0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334, 0.09333333333333334], terrain: 0, water: 0, upkeep: 1, upkeepCut: 0,
    platform: [20, 20], quoteRows: [12, 15] },
} as const;

export const TRAIN_TYPES = {
  train: { topKmh: 160, dwellS: 30, turnaroundS: 180, ridersScale: 1, maxCars: 20, newCars: null,
    runTrainKm: 4, runCarKm: 2, wearTrainKm: 0, carPrice: 2.5, fleet: 0, pick: true },
  highSpeed: { topKmh: 320, dwellS: 30, turnaroundS: 180, ridersScale: 1, maxCars: 20, newCars: null,
    runTrainKm: 5, runCarKm: 3, wearTrainKm: 0, carPrice: 3.75, fleet: 1, pick: true },
  tram: { topKmh: 75, dwellS: 30, turnaroundS: 120, ridersScale: 1, maxCars: 4, newCars: 2,
    runTrainKm: 4, runCarKm: 2, wearTrainKm: 0, carPrice: 2, fleet: 4, pick: false },
  monorail: { topKmh: 80, dwellS: 30, turnaroundS: 180, ridersScale: 1, maxCars: 6, newCars: null,
    runTrainKm: 4, runCarKm: 2, wearTrainKm: 0, carPrice: 3, fleet: 8, pick: false },
  metro: { topKmh: 100, dwellS: 25, turnaroundS: 180, ridersScale: 1, maxCars: 12, newCars: null,
    runTrainKm: 4, runCarKm: 2.5, wearTrainKm: 0, carPrice: 2.5, fleet: 0, pick: true },
  intercity: { topKmh: 160, dwellS: 60, turnaroundS: 180, ridersScale: 0.875, maxCars: 20, newCars: null,
    runTrainKm: 4, runCarKm: 2, wearTrainKm: 0, carPrice: 2.5, fleet: 0, pick: true },
  smallBoat: { topKmh: 65, dwellS: 60, turnaroundS: 300, ridersScale: 1, maxCars: 1, newCars: null,
    runTrainKm: 30, runCarKm: 0, wearTrainKm: 0, carPrice: 15, fleet: 5, pick: false },
  mediumBoat: { topKmh: 45, dwellS: 60, turnaroundS: 300, ridersScale: 2, maxCars: 1, newCars: null,
    runTrainKm: 30, runCarKm: 0, wearTrainKm: 0, carPrice: 8, fleet: 3, pick: false },
  largeBoat: { topKmh: 45, dwellS: 300, turnaroundS: 1200, ridersScale: 8, maxCars: 1, newCars: null,
    runTrainKm: 75, runCarKm: 0, wearTrainKm: 0, carPrice: 50, fleet: 6, pick: false },
  rubberTyred: { topKmh: 80, dwellS: 25, turnaroundS: 180, ridersScale: 1, maxCars: 10, newCars: null,
    runTrainKm: 4, runCarKm: 3.5, wearTrainKm: 0, carPrice: 2.5, fleet: 9, pick: false },
  cabin: { topKmh: 21.6, dwellS: 30, turnaroundS: 60, ridersScale: 0.041666666666666664, maxCars: 1, newCars: null,
    runTrainKm: 0.3, runCarKm: 0, wearTrainKm: 0, carPrice: 0.1, fleet: 10, pick: false },
} as const;

export const NEXT_CHANGES = [
  [TRACK_SPECS.regular, { upkeepCut: 200 }],
  [TRACK_SPECS.highSpeed, { upkeepCut: 200 }],
  [TRACK_SPECS.streetTram, { minRadius: 15, upkeepCut: 100 }],
  [TRACK_SPECS.tram, { minRadius: 15, upkeepCut: 100 }],
  [TRACK_SPECS.monorail, { upkeepCut: 200 }],
  [TRACK_SPECS.rubberTyred, { upkeepCut: 200 }],
  [TRAIN_TYPES.train, { topKmh: 140, ridersScale: 0.9375, wearTrainKm: 0.5 }],
  [TRAIN_TYPES.highSpeed, { dwellS: 60, ridersScale: 0.875, wearTrainKm: 0.5 }],
  [TRAIN_TYPES.tram, { ridersScale: 0.75, wearTrainKm: 0.25 }],
  [TRAIN_TYPES.monorail, { wearTrainKm: 0.5 }],
  [TRAIN_TYPES.metro, { wearTrainKm: 0.5 }],
  [TRAIN_TYPES.intercity, { wearTrainKm: 0.5 }],
  [TRAIN_TYPES.rubberTyred, { wearTrainKm: 0.5 }],
] as const;

export const BASE_M_PER_KM = 75;
export const SINGLE_TRACK_COST = 0.6;
export const STATION_FIXED_M = 50;
export const STATION_LEVEL_200 = [175.0, 150.0, 125.0, 100.0, 75.0, 25.0, 40.0, 55.0, 70.0, 85.0, 100.0] as const;
export const SINGLE_STATION_COST = 0.7;
export const WATER_COST = 2;
export const WATER_SURCHARGE = 2.5;
export const HAND_STATION_REACH_M = 120;
