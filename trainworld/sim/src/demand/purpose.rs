//! Trip purposes (T-5990): every fact about a purpose is written once, in its row of `TABLE`, in
//! `days`' purpose order (work, the everyday layer's seven kinds, the regional market's longer
//! trips). The lists other files read (`KINDS`, `OUTWARD`, `RETURN`) are computed from the rows.
//! Rows are written one field per line: the wiki's markers read them (`wiki/RULES.md`).
use super::days::{everyday, LONGER, PURPOSES, WORK};
use super::everyday::KIND_COUNT;
use super::network::PERIODS;

/// Where a purpose's destination samples are drawn from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Draw {
    /// From the home end, weighed by their cells' own distance (T-5953, `Sampler::sample`).
    Homes,
    /// From the activity site, the site's enrollment the budget.
    Site,
    /// Over the origin cells, rescaled per site so each site keeps its total (`airport_draw`); not
    /// weighed by cells, which would move trips between sites.
    Spread,
}

#[derive(Clone, Copy, Debug)]
pub struct Purpose {
    /// Its name in `set_extra` (`rate_errands`), the pack's `everyday` block and its arrays.
    pub key: &'static str,
    /// A weekday's share of its outward trips (to work, to the activity; the market's one share)
    /// and of its trips home starting in each period, in `PERIOD_HOURS` order.
    pub out: [f32; PERIODS],
    pub ret: [f32; PERIODS],
    /// The default of `Params::everyday_rate`: outings per resident (per enrolled student for school
    /// and university); an attraction's multiplies its visits. A pack's `everyday` block (its
    /// country's survey, T-509 stage 4) overrides it.
    pub rate: f32,
    /// The default of `Params::everyday_decay_m`, metres: one worldwide set (T-637), which no pack
    /// overrides.
    pub decay_m: f32,
    /// T-1092: `CENTRAL_SHARE` of its outings go to central destinations.
    pub central: bool,
    pub draw: Draw,
    /// Few samples a cell (T-142, `Sampling::max_few`): a handful of destinations, or nobody looks
    /// at one cell's trips alone. Each sample costs the same at opening and in `set_network`.
    pub few: bool,
    /// T-2196, the ferry fans (docs/demand-mode.md): this share of its trips count each minute
    /// aboard a ferry at `FAN_RIDE_W` of a minute.
    pub fan_share: f32,
    /// The car's weight in its mode choice (time, money and parking alike).
    pub car_mul: f32,
}

/// What an everyday outing is unless its row says otherwise. T-3892 (Anita, 2026-11-20: "slightly
/// increase ... broaden them to all types, maybe half as much for work or medical or airport"):
/// 15% of every purpose's trips are ferry fans, half that for work, airport and medical trips.
pub const OUTING: Purpose = Purpose {
    key: "",
    out: [0.0; PERIODS],
    ret: [0.0; PERIODS],
    rate: 0.0,
    decay_m: 0.0,
    central: false,
    draw: Draw::Homes,
    few: false,
    fan_share: 0.15,
    car_mul: 1.0,
};

/// Commutes (`api.rs`). Judgement after US travel-survey commute start times; notes/T-026.md.
pub const WORK_ROW: Purpose = Purpose {
    key: "work",
    out: [0.70, 0.12, 0.06, 0.04, 0.08],
    ret: [0.02, 0.18, 0.58, 0.16, 0.06],
    fan_share: 0.075,
    ..OUTING
};
pub const ERRANDS_ROW: Purpose = Purpose {
    key: "errands",
    out: [0.10, 0.55, 0.30, 0.04, 0.01],
    ret: [0.06, 0.49, 0.36, 0.08, 0.01],
    rate: 0.3,
    decay_m: 1000.0,
    central: true,
    ..OUTING
};
pub const SOCIAL_ROW: Purpose = Purpose {
    key: "social",
    out: [0.05, 0.35, 0.42, 0.17, 0.01],
    ret: [0.02, 0.25, 0.43, 0.27, 0.03],
    rate: 0.2,
    decay_m: 1000.0,
    central: true,
    ..OUTING
};
/// T-3624: a trip to school weighs its car this many times, in mode choice only: pupils are
/// driven by a parent who makes the drive too, so school leans to walking and transit (Anita,
/// 2026-11-18: about twice; one factor, nothing else). University keeps 1.
pub const SCHOOL_ROW: Purpose = Purpose {
    key: "school",
    out: [0.94, 0.04, 0.015, 0.004, 0.001],
    ret: [0.01, 0.82, 0.15, 0.018, 0.002],
    rate: 0.9,
    decay_m: 1400.0,
    draw: Draw::Site,
    car_mul: 2.0,
    ..OUTING
};
pub const UNIVERSITY_ROW: Purpose = Purpose {
    key: "university",
    out: [0.65, 0.27, 0.07, 0.009, 0.001],
    ret: [0.04, 0.42, 0.42, 0.11, 0.01],
    rate: 0.8,
    decay_m: 3500.0,
    draw: Draw::Site,
    ..OUTING
};
/// T-142: the airport's own daily ground trips (`airport_trips`). Early flights put some trips to
/// it before 6; arrivals run late into the evening.
pub const AIRPORT_ROW: Purpose = Purpose {
    key: "airport",
    out: [0.30, 0.35, 0.22, 0.06, 0.07],
    ret: [0.12, 0.33, 0.28, 0.24, 0.03],
    rate: 1.0,
    decay_m: 20000.0,
    draw: Draw::Spread,
    few: true,
    fan_share: 0.075,
    ..OUTING
};
/// T-142: to appointments, and visitors.
pub const MEDICAL_ROW: Purpose = Purpose {
    key: "medical",
    out: [0.30, 0.55, 0.12, 0.02, 0.01],
    ret: [0.08, 0.60, 0.25, 0.05, 0.02],
    rate: 0.04,
    decay_m: 2000.0,
    few: true,
    fan_share: 0.075,
    ..OUTING
};
/// T-263: each attraction's visits (`beside_with`), at social's timing (notes/T-263.md); the
/// chance halves every 10 km.
pub const ATTRACTIONS_ROW: Purpose = Purpose {
    key: "attractions",
    out: SOCIAL_ROW.out,
    ret: SOCIAL_ROW.ret,
    rate: 1.0,
    decay_m: 14427.0,
    draw: Draw::Spread,
    few: true,
    ..OUTING
};
/// The regional market's longer trips (`intercity.rs`): one share for both ways.
pub const LONGER_ROW: Purpose = Purpose {
    key: "longer",
    out: [0.20, 0.35, 0.25, 0.15, 0.05],
    fan_share: 0.0,
    ..OUTING
};

pub const TABLE: [Purpose; PURPOSES] =
    [WORK_ROW, ERRANDS_ROW, SOCIAL_ROW, SCHOOL_ROW, UNIVERSITY_ROW, AIRPORT_ROW, MEDICAL_ROW, ATTRACTIONS_ROW, LONGER_ROW];

/// Everyday kinds (`days::everyday` gives a kind's row).
pub const SCHOOL: usize = 2;
pub const UNIVERSITY: usize = 3;
pub const AIRPORT: usize = 4;
pub const ATTRACTION: usize = 6;

/// Everyday kind `kind`'s row.
#[inline]
pub const fn ev(kind: usize) -> Purpose {
    TABLE[everyday(kind)]
}

/// The everyday kinds' keys, in kind order (`info`, `part_loads`, `selection`; the app's
/// `EVERYDAY_KEYS`).
pub const KINDS: [&str; KIND_COUNT] = {
    let mut v = [""; KIND_COUNT];
    let mut k = 0;
    while k < KIND_COUNT {
        v[k] = ev(k).key;
        k += 1;
    }
    v
};
/// The everyday kinds' weekday shares, outward and return (`Purpose::out`, `ret`).
pub const OUTWARD: [[f32; PERIODS]; KIND_COUNT] = shares(true);
pub const RETURN: [[f32; PERIODS]; KIND_COUNT] = shares(false);
const fn shares(out: bool) -> [[f32; PERIODS]; KIND_COUNT] {
    let mut v = [[0.0; PERIODS]; KIND_COUNT];
    let mut k = 0;
    while k < KIND_COUNT {
        v[k] = if out { ev(k).out } else { ev(k).ret };
        k += 1;
    }
    v
}
const _: () = assert!(WORK == 0 && LONGER == PURPOSES - 1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_sit_at_their_indices() {
        let key = |p: usize| TABLE[p].key;
        assert_eq!((key(WORK), key(LONGER)), ("work", "longer"));
        let kinds = [(SCHOOL, "school"), (UNIVERSITY, "university"), (AIRPORT, "airport"), (ATTRACTION, "attractions")];
        for (k, name) in kinds {
            assert_eq!(key(everyday(k)), name);
        }
        assert_eq!(KINDS.to_vec(), (1..PURPOSES - 1).map(key).collect::<Vec<_>>());
        // every timing row sums to 1 (the market's one share in `out`)
        for p in &TABLE {
            assert!((p.out.iter().sum::<f32>() - 1.0).abs() < 1e-6, "{}", p.key);
            let ret: f32 = p.ret.iter().sum();
            assert!((ret - 1.0).abs() < 1e-6 || p.key == "longer" && ret == 0.0, "{}", p.key);
        }
    }
}
