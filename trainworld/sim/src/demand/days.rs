//! docs/demand-runtime.md "Kinds of day".
//!
//! Reweighting weekday loads preserves each period's route and mode choices, including
//! the effects of weekday crowding. Boarding applies the resulting loads to that day's trains.
//!
//! Sources of each purpose row's `day_rate`, `day_out` and `day_ret` (purpose.rs; national, so
//! every US city alike): NHTS 2017 person trips by purpose, weekday
//! (Mon-Fri) against Saturday and against Sunday, person-weighted, linked trips, each rate the mean
//! of the outward and return ratios; England's NTS 0504b agrees on the weekend as a whole
//! (commuting 0.28, shopping 1.26, leisure 1.57). Airport trips follow TSA checkpoint throughput
//! by day of week, 2025 (Saturday 0.92, Sunday 1.11 of a weekday). A day's period shares are the
//! model's weekday shares times NHTS's day/weekday ratio in each period, renormalised
//! (research/weekend/tables.py); school, university, airport and medical keep their weekday
//! timing (NHTS's weekend counts for them are a few hundred trips). notes/T-170.md.
//! Longer trips use Anita's weekend rates (T-8341), below NHTS's 1.69 and 1.48.

use super::network::PERIODS;
use super::purpose::{DayShares, LONGER, LONGER_WEEK, PURPOSES, TABLE};
use wasm_bindgen::prelude::*;

/// The days a query can be asked for: the six kinds, then the average over a week (T-464).
pub const DAY_KINDS: usize = 7;
pub const WEEKDAY: usize = 0;
pub const SATURDAY: usize = 1;
pub const SUNDAY: usize = 2;
/// A superholiday's days away (T-264): a Sunday with people gone home and visitors in town.
pub const AWAY: usize = 3;
/// A superholiday's going-out day (T-1373): a weekday with the longer trips `RUSH_LONGER` times a
/// stored weekday's, leaning towards smaller places (`intercity::Market::lean`); its coming-back day, a
/// Sunday with the same longer trips leaning back.
pub const OUT: usize = 4;
pub const BACK: usize = 5;
pub const AVERAGE: usize = 6;
/// Longer trips on a going-out or coming-back day per stored trip, independent of weekend rates.
pub const RUSH_LONGER: f32 = 2.0;
/// Which way a day's longer trips lean (T-1373): towards smaller places going out (+1), back from
/// them (-1), else neither (0).
pub fn lean_sign(day: usize) -> f32 {
    match day {
        OUT => 1.,
        BACK => -1.,
        _ => 0.,
    }
}
/// Weekdays, Saturdays and Sundays in a week, the average's weights.
const WEEK: [f32; 3] = [5.0 / 7.0, 1.0 / 7.0, 1.0 / 7.0];

/// Keep the fitted week's total when the longer trips' weekend rates change.
pub(super) const fn weekday_rate(p: usize) -> f32 {
    if p == LONGER {
        let r = TABLE[p].day_rate;
        LONGER_WEEK / (5.0 + r[0] + r[1])
    } else {
        1.0
    }
}

fn weekday_shares(p: usize, q: usize) -> (f32, f32) {
    let rate = weekday_rate(p);
    (rate * TABLE[p].out[q], rate * TABLE[p].ret[q])
}

/// Trips of purpose `p` on `day` per stored trip.
pub fn day_rate(day: usize, p: usize) -> f32 {
    let r = TABLE[p].day_rate;
    let wd = weekday_rate(p);
    match day {
        OUT | BACK if p == LONGER => RUSH_LONGER,
        WEEKDAY | OUT => wd,
        AVERAGE => wd * (WEEK[0] + WEEK[1] * r[0] + WEEK[2] * r[1]),
        AWAY => wd * TABLE[p].away * r[1],
        BACK => wd * r[1],
        d => wd * r[d.min(SUNDAY) - 1],
    }
}

/// T-5958: how far a day's trips of purpose `p` lean towards touristy places: a pair's trips on `day`
/// are times `1 + tour_tilt x (t_a + t_b)` on top of `day_rate`, each end's touristiness 0-1. The
/// row's Saturday or Sunday figure (`day_tour`), a Sunday's on an away day; on the average day the
/// weekend's share of the average's trips, so its daily total is exact; 0 on a weekday and on the
/// rush days (a weekday's weight is exactly 1; the rush days take only their lean).
#[inline]
pub fn tour_tilt(day: usize, p: usize) -> f32 {
    let (r, t) = (TABLE[p].day_rate, TABLE[p].day_tour);
    match day {
        SATURDAY => t[0],
        SUNDAY | AWAY => t[1],
        AVERAGE => weekday_rate(p) * (WEEK[1] * r[0] * t[0] + WEEK[2] * r[1] * t[1]) / day_rate(AVERAGE, p),
        _ => 0.,
    }
}

/// Departures of purpose `p` in period `q` on `day` per stored trip, from a weekday's share `wd`
/// and the purpose's day shares `days` (outward or return).
fn share(day: usize, p: usize, q: usize, wd: f32, days: DayShares) -> f32 {
    let timing = |d: usize| days[d].map_or(wd, |s| s[q]);
    match day {
        AVERAGE => WEEK[0] * weekday_rate(p) * wd
            + WEEK[1] * day_rate(SATURDAY, p) * timing(0)
            + WEEK[2] * day_rate(SUNDAY, p) * timing(1),
        WEEKDAY | OUT => day_rate(day, p) * wd,
        d => day_rate(d, p) * timing(d.min(SUNDAY) - 1),
    }
}

/// Outward trips of purpose `p` departing in period `q` on `day` per stored outward trip.
pub fn share_out(day: usize, p: usize, q: usize) -> f32 {
    share(day, p, q, TABLE[p].out[q], TABLE[p].day_out)
}

/// As `share_out` for the trips home.
pub fn share_ret(day: usize, p: usize, q: usize) -> f32 {
    share(day, p, q, TABLE[p].ret[q], TABLE[p].day_ret)
}

/// Riders of purpose `p` in period `q` on `day` per rider on a weekday, both directions
/// together: exactly 1 on a weekday.
pub fn load_factor(day: usize, p: usize, q: usize) -> f32 {
    if day == WEEKDAY {
        return 1.0;
    }
    let (o, r) = weekday_shares(p, q);
    if o + r <= 0.0 {
        return 0.0;
    }
    (share_out(day, p, q) + share_ret(day, p, q)) / (o + r)
}

/// Every load factor for the main thread: `[day][purpose][period]`, then `day_rate` per day and
/// purpose (`DAY_KINDS * PURPOSES` more), then per day the longer trips' `lean_sign` and
/// `tour_tilt` (`2 * DAY_KINDS` more).
#[wasm_bindgen]
pub fn day_factors() -> Vec<f32> {
    let mut out = vec![];
    for d in 0..DAY_KINDS {
        for p in 0..PURPOSES {
            for q in 0..PERIODS {
                out.push(load_factor(d, p, q));
            }
        }
    }
    for d in 0..DAY_KINDS {
        for p in 0..PURPOSES {
            out.push(day_rate(d, p));
        }
    }
    for d in 0..DAY_KINDS {
        out.extend([lean_sign(d), tour_tilt(d, LONGER)]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::purpose::{everyday, WORK};
    use super::*;

    #[test]
    fn day_shares_sum_to_one_and_weekday_is_the_tables() {
        for (k, day) in [SATURDAY, SUNDAY].into_iter().enumerate() {
            for p in 0..PURPOSES {
                let row = &TABLE[p];
                for t in [&row.day_out[k], &row.day_ret[k]].into_iter().flatten() {
                    assert!((t.iter().sum::<f32>() - 1.0).abs() < 1e-5, "day {day} purpose {p}");
                }
                let out: f32 = (0..PERIODS).map(|q| share_out(day, p, q)).sum();
                let wd: f32 = (0..PERIODS).map(|q| share_out(WEEKDAY, p, q)).sum();
                assert!((out - row.day_rate[k] * wd).abs() < 1e-4, "day {day} purpose {p}");
                // the day's riders over a weekday's are the rate, both directions together
                let (mut wd, mut dd) = (0.0, 0.0);
                for q in 0..PERIODS {
                    let (o, r) = weekday_shares(p, q);
                    wd += o + r;
                    dd += (o + r) * load_factor(day, p, q);
                }
                assert!((dd / wd - row.day_rate[k]).abs() < 1e-4, "day {day} purpose {p}");
            }
        }
        for p in 0..PURPOSES {
            for q in 0..PERIODS {
                assert_eq!(load_factor(WEEKDAY, p, q), 1.0);
            }
        }
        assert_eq!(share_out(WEEKDAY, WORK, 0), TABLE[WORK].out[0]);
        assert_eq!(share_ret(WEEKDAY, everyday(1), 3), TABLE[everyday(1)].ret[3]);
    }

    /// docs/demand-rules.md "Calendar" M45, M52 and M54.
    #[test]
    fn longer_trips_keep_the_fitted_week_and_holiday_rush() {
        for (day, want) in [(WEEKDAY, 1.06104), (SATURDAY, 1.48545), (SUNDAY, 1.37935), (AVERAGE, 1.16714), (OUT, 2.), (BACK, 2.)] {
            assert!((day_rate(day, LONGER) - want).abs() < 1e-5, "day {day}");
            let total: f32 = (0..PERIODS).map(|q| share_out(day, LONGER, q)).sum();
            assert!((total - want).abs() < 1e-5, "day {day} periods");
        }
    }

    #[test]
    fn an_away_day_is_a_scaled_sunday() {
        for p in 0..PURPOSES {
            let away = TABLE[p].away;
            assert!((day_rate(AWAY, p) - away * day_rate(SUNDAY, p)).abs() < 1e-6, "purpose {p}");
            for q in 0..PERIODS {
                assert!((load_factor(AWAY, p, q) - away * load_factor(SUNDAY, p, q)).abs() < 1e-5, "purpose {p} period {q}");
            }
        }
        assert_eq!(TABLE[everyday(1)].away, 0.7);
        assert_eq!(TABLE[everyday(6)].away, 1.5);
        assert_eq!(TABLE[WORK].away, 1.0);
        assert_eq!(TABLE[LONGER].away, 1.0);
    }

    /// docs/demand-rules.md "Calendar" M52 and M53.
    #[test]
    fn rush_days_are_a_weekday_and_a_sunday_with_the_rush_longer_trips() {
        for p in 0..PURPOSES {
            let (out, back) = if p == LONGER { (RUSH_LONGER, RUSH_LONGER) } else { (1.0, day_rate(SUNDAY, p)) };
            assert!((day_rate(OUT, p) - out).abs() < 1e-6, "purpose {p}");
            assert!((day_rate(BACK, p) - back).abs() < 1e-6, "purpose {p}");
            let (mut wd, mut o, mut b) = (0.0, 0.0, 0.0);
            for q in 0..PERIODS {
                let (x, y) = weekday_shares(p, q);
                wd += x + y;
                o += (x + y) * load_factor(OUT, p, q);
                b += (x + y) * load_factor(BACK, p, q);
                if p != LONGER {
                    assert_eq!(load_factor(OUT, p, q), 1.0);
                    assert!((load_factor(BACK, p, q) - load_factor(SUNDAY, p, q)).abs() < 1e-6);
                }
            }
            let (out, back) = if p == LONGER { (1.88494, 1.88494) } else { (out, back) };
            assert!((o / wd - out).abs() < 1e-4 && (b / wd - back).abs() < 1e-4, "purpose {p}");
        }
        // the coming-back day's longer trips keep a Sunday's timing
        for q in 0..PERIODS {
            let want = RUSH_LONGER / day_rate(SUNDAY, LONGER) * share_out(SUNDAY, LONGER, q);
            assert!((share_out(BACK, LONGER, q) - want).abs() < 1e-6);
        }
        assert_eq!((lean_sign(OUT), lean_sign(BACK), lean_sign(WEEKDAY), lean_sign(AVERAGE)), (1., -1., 0., 0.));
    }

    /// T-5958: only the longer trips lean towards touristy places, on weekends and away days; no
    /// tilt on a weekday or the rush days, and the average day's adds up.
    #[test]
    fn weekends_and_away_days_tilt_the_longer_trips_alone() {
        for p in 0..PURPOSES {
            for d in [WEEKDAY, OUT, BACK] {
                assert_eq!(tour_tilt(d, p), 0., "day {d} purpose {p}");
            }
            if p != LONGER {
                assert!((0..DAY_KINDS).all(|d| tour_tilt(d, p) == 0.), "purpose {p}");
            }
        }
        let (r, t) = (TABLE[LONGER].day_rate, TABLE[LONGER].day_tour);
        assert_eq!(t, [0.5, 0.5]);
        assert_eq!((tour_tilt(SATURDAY, LONGER), tour_tilt(SUNDAY, LONGER), tour_tilt(AWAY, LONGER)), (t[0], t[1], t[1]));
        // the average day's tilted trips are the weekend days' over seven
        let want = weekday_rate(LONGER) * (r[0] * t[0] + r[1] * t[1]) / 7.;
        assert!((tour_tilt(AVERAGE, LONGER) * day_rate(AVERAGE, LONGER) - want).abs() < 1e-6);
        let f = day_factors();
        let tail = DAY_KINDS * PURPOSES * (PERIODS + 1);
        assert_eq!(f.len(), tail + 2 * DAY_KINDS);
        for d in 0..DAY_KINDS {
            assert_eq!((f[tail + 2 * d], f[tail + 2 * d + 1]), (lean_sign(d), tour_tilt(d, LONGER)));
        }
    }

    #[test]
    fn the_average_day_is_five_weekdays_a_saturday_and_a_sunday_over_seven() {
        for p in 0..PURPOSES {
            let r = TABLE[p].day_rate;
            let week = if p == LONGER { LONGER_WEEK } else { 5.0 + r[0] + r[1] };
            assert!((day_rate(AVERAGE, p) - week / 7.0).abs() < 1e-6, "purpose {p}");
            for q in 0..PERIODS {
                let want = (5.0 + load_factor(SATURDAY, p, q) + load_factor(SUNDAY, p, q)) / 7.0;
                assert!((load_factor(AVERAGE, p, q) - want).abs() < 1e-5, "purpose {p} period {q}");
            }
        }
    }
}
