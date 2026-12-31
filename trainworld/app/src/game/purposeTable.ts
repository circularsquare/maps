// Written from sim/src/demand/purpose.rs `TABLE` by its test `write_purpose_table`; edit the rows there
// (`purpose_table_file_is_current` fails while this file is out of step with them).

/** Trip purposes in the sim's order (`day_factors()`, the demand results): work, the everyday kinds, the longer trips. */
export const PURPOSE_KEYS = ["work", "errands", "social", "school", "university", "airport", "medical", "attractions", "longer"] as const;

/** The everyday kinds whose outings cross zone lines, in the order of `IntercityApi.selection`'s blocks (`E_CROSS`). */
export const CROSS_KINDS = [0, 1, 2, 3, 4, 5] as const;

export const LONGER_WEEK = 8.17;

/** The part of a longer trip's ordinary draw that is a holiday: inside a country, across a border. */
export const HOLIDAY_B = [0.25, 0.4] as const;

/** The farthest an airport draws its trips from, metres. */
export const AIR_REACH_MAX_M = 150000;

/** By purpose: a weekday's outward and return period shares, a Saturday's and a Sunday's trips per weekday's and
 * their outward and return shares (null: the weekday's), an away day's trips per Sunday's. The longer trips' two
 * ways share `out`, so their `ret` is all zeros. */
export const PURPOSE_DAYS = {
  work: { out: [0.7, 0.12, 0.06, 0.04, 0.08], ret: [0.02, 0.18, 0.58, 0.16, 0.06], dayRate: [0.37, 0.24], dayOut: [[0.586, 0.15, 0.115, 0.063, 0.086], [0.483, 0.177, 0.117, 0.127, 0.096]], dayRet: [[0.04, 0.184, 0.371, 0.304, 0.101], [0.051, 0.163, 0.359, 0.267, 0.16]], away: 1 },
  errands: { out: [0.1, 0.55, 0.3, 0.04, 0.01], ret: [0.06, 0.49, 0.36, 0.08, 0.01], dayRate: [1.39, 1.05], dayOut: [[0.11, 0.623, 0.228, 0.031, 0.008], [0.082, 0.643, 0.232, 0.035, 0.008]], dayRet: [[0.07, 0.572, 0.283, 0.067, 0.008], [0.06, 0.599, 0.271, 0.065, 0.005]], away: 0.7 },
  social: { out: [0.05, 0.35, 0.42, 0.17, 0.01], ret: [0.02, 0.25, 0.43, 0.27, 0.03], dayRate: [1.54, 1.67], dayOut: [[0.059, 0.44, 0.335, 0.16, 0.006], [0.096, 0.516, 0.276, 0.108, 0.004]], dayRet: [[0.016, 0.31, 0.395, 0.221, 0.058], [0.014, 0.456, 0.368, 0.147, 0.015]], away: 0.7 },
  school: { out: [0.94, 0.04, 0.015, 0.004, 0.001], ret: [0.01, 0.82, 0.15, 0.018, 0.002], dayRate: [0.11, 0.06], dayOut: [null, null], dayRet: [null, null], away: 0.7 },
  university: { out: [0.65, 0.27, 0.07, 0.009, 0.001], ret: [0.04, 0.42, 0.42, 0.11, 0.01], dayRate: [0.3, 0.14], dayOut: [null, null], dayRet: [null, null], away: 0.7 },
  airport: { out: [0.3, 0.35, 0.22, 0.06, 0.07], ret: [0.12, 0.33, 0.28, 0.24, 0.03], dayRate: [0.92, 1.11], dayOut: [null, null], dayRet: [null, null], away: 1 },
  medical: { out: [0.3, 0.55, 0.12, 0.02, 0.01], ret: [0.08, 0.6, 0.25, 0.05, 0.02], dayRate: [0.3, 0.18], dayOut: [null, null], dayRet: [null, null], away: 0.7 },
  attractions: { out: [0.05, 0.35, 0.42, 0.17, 0.01], ret: [0.02, 0.25, 0.43, 0.27, 0.03], dayRate: [1.54, 1.67], dayOut: [[0.059, 0.44, 0.335, 0.16, 0.006], [0.096, 0.516, 0.276, 0.108, 0.004]], dayRet: [[0.016, 0.31, 0.395, 0.221, 0.058], [0.014, 0.456, 0.368, 0.147, 0.015]], away: 1.5 },
  longer: { out: [0.3, 0.35, 0.2, 0.1, 0.05], ret: [0, 0, 0, 0, 0], dayRate: [1.4, 1.3], dayOut: [[0.166, 0.314, 0.196, 0.295, 0.029], [0.133, 0.394, 0.285, 0.166, 0.022]], dayRet: [null, null], away: 1 },
} as const;
