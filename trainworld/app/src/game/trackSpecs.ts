// Generated from params.rs by app_tables.rs. Update with agent_cargo.py test write_track_specs --ignored.

export const TRACK_SPECS = {
  regular: { id: 0, name: "regular", family: 0, joinGroup: 0, lowestLevel: -30, vCapKmh: 160, minRadius: 25,
    priceScale: 1, levelMult: [2.8, 2.4, 2.0, 1.6, 1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], terrain: 1, terrainUnder: 1, water: 1, upkeep: 1, upkeepCut: 200,
    platform: [60, 400], quoteRows: [2, 1], grade: 0.06666666666666667, stationM: [75, 90, 125] },
  highSpeed: { id: 1, name: "highSpeed", family: 0, joinGroup: 0, lowestLevel: -30, vCapKmh: 320, minRadius: 50,
    priceScale: 1.5, levelMult: [2.7999999999999994, 2.4, 2.0, 1.6000000000000003, 1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], terrain: 1, terrainUnder: 1, water: 1, upkeep: 1.5, upkeepCut: 200,
    platform: [60, 400], quoteRows: [3, 6], grade: 0.06666666666666667, stationM: [75, 90, 125] },
  streetTram: { id: 2, name: "streetTram", family: 1, joinGroup: 0, lowestLevel: -30, vCapKmh: 60, minRadius: 15,
    priceScale: 1, levelMult: [2.4, 2.0, 1.6, 1.2, 0.6, 0.1, 0.6, 1.1, 1.6, 2.1, 2.6], terrain: 0.25, terrainUnder: 0.25, water: 0.5, upkeep: 0.6, upkeepCut: 100,
    platform: [20, 80], quoteRows: [5, 8], grade: 0.10666666666666667, stationM: [4, 18, 25] },
  tram: { id: 3, name: "tram", family: 1, joinGroup: 0, lowestLevel: -30, vCapKmh: 75, minRadius: 15,
    priceScale: 1, levelMult: [2.4, 2.0, 1.6, 1.2, 0.6, 0.5, 0.6, 1.1, 1.6, 2.1, 2.6], terrain: 0.25, terrainUnder: 0.25, water: 1, upkeep: 1, upkeepCut: 100,
    platform: [20, 80], quoteRows: [4, 7], grade: 0.10666666666666667, stationM: [4, 18, 25] },
  busway: { id: 4, name: "busway", family: 2, joinGroup: 1, lowestLevel: -30, vCapKmh: 60, minRadius: 12,
    priceScale: 1, levelMult: [1.5999999999999999, 1.3333333333333333, 1.0666666666666667, 0.7999999999999999, 0.39999999999999997, 0.3333333333333333, 0.39999999999999997, 0.7333333333333334, 1.0666666666666667, 1.4, 1.7333333333333334], terrain: 0.25, terrainUnder: 0.25, water: 1, upkeep: 1, upkeepCut: 0,
    platform: [40, 40], quoteRows: [9, 9], grade: 0.10666666666666667, stationM: [2, 2.4, 3.3333333333333335] },
  monorail: { id: 5, name: "monorail", family: 3, joinGroup: 2, lowestLevel: -30, vCapKmh: 80, minRadius: 30,
    priceScale: 1, levelMult: [2.8, 2.4, 2.0, 1.6, 1.0, 0.6, 0.75, 1.125, 1.5, 1.875, 2.25], terrain: 0.5, terrainUnder: 1, water: 1, upkeep: 1, upkeepCut: 200,
    platform: [40, 120], quoteRows: [10, 13], grade: 0.09302325581395349, stationM: [57, 68.4, 95] },
  rubberTyred: { id: 6, name: "rubberTyred", family: 4, joinGroup: 3, lowestLevel: -30, vCapKmh: 80, minRadius: 25,
    priceScale: 1, levelMult: [2.8, 2.4, 2.0, 1.6, 1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], terrain: 1, terrainUnder: 1, water: 1, upkeep: 1, upkeepCut: 200,
    platform: [40, 200], quoteRows: [11, 14], grade: 0.13333333333333333, stationM: [75, 90, 125] },
  cable: { id: 7, name: "cable", family: 5, joinGroup: 4, lowestLevel: 1, vCapKmh: 21.6, minRadius: 2.5,
    priceScale: 1, levelMult: [0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333, 0.13333333333333333], terrain: 0, terrainUnder: 0, water: 0, upkeep: 0.2, upkeepCut: 0,
    platform: [20, 20], quoteRows: [12, 15], grade: 0.4, stationM: [null, 10, null] },
  maglev: { id: 8, name: "maglev", family: 6, joinGroup: 5, lowestLevel: -30, vCapKmh: 600, minRadius: 100,
    priceScale: 4.5, levelMult: [2.8, 2.4, 2.0, 1.6, 1.0, 0.5, 0.5926666666666667, 0.7037777777777777, 0.8148888888888889, 0.9259999999999999, 1.037111111111111], terrain: 1, terrainUnder: 1, water: 1, upkeep: 3, upkeepCut: 200,
    platform: [40, 320], quoteRows: [16, 17], grade: 0.06666666666666667, stationM: [75, 90, 125] },
} as const;

export const TRAIN_TYPES = {
  train: { topKmh: 140, dwellS: 30, turnaroundS: 180, ridersScale: 0.9375, maxCars: 20, newCars: null,
    runTrainKm: 4, runCarKm: 2.5, runFixed: 0, wearTrainKm: 0.5, carPrice: 2.5, fleet: 0, pick: true, holdsTrack: true,
    accel: 1, stopAddsS: 77.39858906525615, perHour: 26.703296703296704,
    averageKmh: { km: [36.91769695253583, 87.39136019180546, 121.68651355500243], mi: [32.20259434275065, 86.23710796318592, 121.12216926339697] } },
  highSpeed: { topKmh: 320, dwellS: 60, turnaroundS: 180, ridersScale: 0.875, maxCars: 20, newCars: null,
    runTrainKm: 5, runCarKm: 3.5, runFixed: 0, wearTrainKm: 0.5, carPrice: 3.75, fleet: 1, pick: true, holdsTrack: true,
    accel: 0.8, stopAddsS: 212.03028549382725, perHour: 16.502546689303905,
    averageKmh: { km: [27.432271540759167, 77.43038779861713, 164.7483078172553], mi: [23.50885521850875, 75.82398967636962, 161.94968752315185] } },
  tram: { topKmh: 75, dwellS: 30, turnaroundS: 120, ridersScale: 0.75, maxCars: 4, newCars: 2,
    runTrainKm: 4, runCarKm: 2.5, runFixed: 0, wearTrainKm: 0.25, carPrice: 2, fleet: 4, pick: false, holdsTrack: true,
    accel: 1, stopAddsS: 52.407407407407845, perHour: 38.00586510263929,
    averageKmh: { km: [35.85392843969015, 61.557948068397714, 71.11761477958662], mi: [31.822105535251385, 61.16746492778687, 70.98672913152153] } },
  monorail: { topKmh: 80, dwellS: 30, turnaroundS: 180, ridersScale: 0.8125, maxCars: 6, newCars: null,
    runTrainKm: 2, runCarKm: 2.5, runFixed: 0, wearTrainKm: 0.5, carPrice: 3, fleet: 8, pick: false, holdsTrack: true,
    accel: 1, stopAddsS: 54.15123456790025, perHour: 33.63321799307958,
    averageKmh: { km: [36.30817120622569, 64.48117640555034, 75.4597357227191], mi: [32.05812226783898, 64.0387013158875, 75.30750339210134] } },
  metro: { topKmh: 100, dwellS: 25, turnaroundS: 180, ridersScale: 1, maxCars: 12, newCars: null,
    runTrainKm: 4, runCarKm: 3, runFixed: 0, wearTrainKm: 0.5, carPrice: 2.5, fleet: 0, pick: true, holdsTrack: true,
    accel: 1.2, stopAddsS: 53.85802469135797, perHour: 30.955414012738853,
    averageKmh: { km: [40.06319983513087, 76.96977695657912, 93.0403222590037], mi: [35.06230818570796, 76.34352677708485, 92.81025088941617] } },
  intercity: { topKmh: 160, dwellS: 60, turnaroundS: 180, ridersScale: 0.875, maxCars: 20, newCars: null,
    runTrainKm: 4, runCarKm: 2.5, runFixed: 0, wearTrainKm: 0.5, carPrice: 2.5, fleet: 0, pick: true, holdsTrack: true,
    accel: 0.9, stopAddsS: 119.02777777777828, perHour: 24.98714652956298,
    averageKmh: { km: [27.862628076140393, 77.74445110977804, 126.53160849402003], mi: [23.854008973254498, 76.34643718402234, 125.59584172314393] } },
  smallBoat: { topKmh: 65, dwellS: 60, turnaroundS: 300, ridersScale: 1, maxCars: 1, newCars: null,
    runTrainKm: 30, runCarKm: 0, runFixed: 0, wearTrainKm: 0, carPrice: 15, fleet: 5, pick: false, holdsTrack: false,
    accel: 0.25, stopAddsS: 132.22222222222263, perHour: null,
    averageKmh: { km: [19.303869601955373, 43.99415082515144, 58.06851864617081], mi: [16.699543978109638, 43.493507056855336, 57.848791107505534] } },
  mediumBoat: { topKmh: 45, dwellS: 60, turnaroundS: 300, ridersScale: 2, maxCars: 1, newCars: null,
    runTrainKm: 30, runCarKm: 0, runFixed: 0, wearTrainKm: 0, carPrice: 8, fleet: 3, pick: false, holdsTrack: false,
    accel: 0.2, stopAddsS: 122.5, perHour: null,
    averageKmh: { km: [17.77777777777778, 34.44976076555024, 41.79970972423803], mi: [15.501476504780555, 34.16446070484057, 41.69409392277969] } },
  largeBoat: { topKmh: 45, dwellS: 300, turnaroundS: 1200, ridersScale: 8, maxCars: 1, newCars: null,
    runTrainKm: 75, runCarKm: 0, runFixed: 0, wearTrainKm: 0, carPrice: 50, fleet: 6, pick: false, holdsTrack: false,
    accel: 0.15, stopAddsS: 383.33333333333394, perHour: null,
    averageKmh: { km: [7.770354658926904, 22.978723404255323, 36.30252100840336], mi: [6.488051705001562, 22.585056718339338, 36.054313107878] } },
  rubberTyred: { topKmh: 80, dwellS: 25, turnaroundS: 180, ridersScale: 1, maxCars: 10, newCars: null,
    runTrainKm: 4, runCarKm: 4, runFixed: 0, wearTrainKm: 0.5, carPrice: 2.5, fleet: 9, pick: false, holdsTrack: true,
    accel: 1.4, stopAddsS: 45.778218694885254, perHour: 33.63321799307958,
    averageKmh: { km: [39.657090123126984, 66.47506615102789, 76.12778405846085], mi: [35.33203631477354, 66.0771660297853, 75.99676267688618] } },
  cabin: { topKmh: 21.6, dwellS: 30, turnaroundS: 60, ridersScale: 0.041666666666666664, maxCars: 1, newCars: null,
    runTrainKm: 0.3, runCarKm: 0, runFixed: 0, wearTrainKm: 0, carPrice: 0.1, fleet: 10, pick: false, holdsTrack: false,
    accel: 1, stopAddsS: 36, perHour: 300,
    averageKmh: { km: [17.763157894736842, 20.705521472392636, 21.369212504946574], mi: [17.028893905191875, 20.675025693730728, 21.361083089992036] } },
  maglev: { topKmh: 600, dwellS: 90, turnaroundS: 180, ridersScale: 0.625, maxCars: 16, newCars: null,
    runTrainKm: 10, runCarKm: 5, runFixed: 0.5, wearTrainKm: 0.1, carPrice: 10, fleet: 11, pick: false, holdsTrack: true,
    accel: 1.4, stopAddsS: 325.6040564373898, perHour: 10.351437699680512,
    averageKmh: { km: [23.557662095552942, 75.1951149792765, 174.20377640855924], mi: [19.86121076605172, 73.47515711832924, 170.79045907072467] } },
} as const;

export const BUS_TYPES = {
  0: { ridersScale: 0.2916666666666667, lengthM: 12, dwellS: 20, runKm: 6, price: 0.6, fleet: 2 },
  1: { ridersScale: 0.5, lengthM: 18, dwellS: 20, runKm: 8, price: 0.9, fleet: 7 },
  2: { ridersScale: 0.5416666666666666, lengthM: 13, dwellS: 32, runKm: 7, price: 0.9, fleet: 12 },
} as const;

export const BASE_M_PER_KM = 75;
export const SPLIT_ROOM = 5;
export const SINGLE_TRACK_COST = 0.6;
export const STATION_FIXED_M = 50;
export const STATION_LEVEL_200 = [175.0, 150.0, 125.0, 100.0, 75.0, 25.0, 40.0, 55.0, 70.0, 85.0, 100.0] as const;
export const SINGLE_STATION_COST = 0.7;
export const SMALL_WATER_M = 100;
export const WATER_COST = 2;
export const WATER_SURCHARGE = 2.5;
export const NEW_LINE_CARS = 5;
export const SLOW_SAVING_AT = 0.7;
export const HAND_STATION_REACH_M = 120;
export const HAND_TRY_STOP_M = 75;
export const HAND_TRY_START_M = 250;
export const HAND_TRY_STATION_M = 145;
export const CABLE_ROUND = { straightM: 5, radiusM: 2 } as const;
export const TURN_MIN_S = 60;
export const PLATFORM_M = 200;
export const STOP_SPACING = { km: [1.0, 5.0, 20.0], mi: [0.5, 3.0, 12.0] } as const;
export const BUS_FIGURES = {
  turnaroundS: 120,
  bus: { topKmh: [25.0, 52.35999999999999], dwellS: 20, stopAddsS: 28,
    averageKmh: [{ km: [20.930232558139537, 24.06417112299465, 24.759284731774414], mi: [20.13459002887885, 24.032128639152074, 24.75079624444757] }, { km: [37.207466127656886, 48.41652762138036, 51.315110320300185], mi: [34.76528940022267, 48.28699271234493, 51.27866137367273] }] },
  doubleDecker: { topKmh: [25.0, 52.35999999999999], dwellS: 32, stopAddsS: 40,
    averageKmh: [{ km: [19.565217391304348, 23.68421052631579, 24.65753424657534], mi: [18.58451118286422, 23.639893621836634, 24.645509043115357] }, { km: [33.10199494239955, 46.90261963532127, 50.87995853937679], mi: [30.388858359897313, 46.729139453003555, 50.82878311455202] }] },
  brt: { topKmh: [35.0, 52.35999999999999], dwellS: 18, stopAddsS: 18,
    averageKmh: [{ km: [29.78723404255319, 33.81642512077294, 34.696406443618336], mi: [28.747907462905953, 33.77574238981482, 34.68568995903347] }, { km: [41.49627516246632, 49.754836747880944, 51.68346346326584], mi: [39.50654674478091, 49.66681719946748, 51.65968844270807] }] },
  busway: { topKmh: [60.0], dwellS: 18, stopAddsS: 25,
    averageKmh: [{ km: [42.35294117647059, 55.38461538461539, 58.775510204081634], mi: [39.530657071366505, 55.23328191209714, 58.732816655938976] }] },
} as const;
