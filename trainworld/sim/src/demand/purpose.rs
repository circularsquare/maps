//! Trip purposes (T-5990): every fact about a purpose is written once, in its row of `TABLE`, in
//! `days`' purpose order (work, the everyday layer's seven kinds, the regional market's longer
//! trips). The lists other files read (`KINDS`, `OUTWARD`, `RETURN`, the crossing lists) are
//! computed from the rows. Rows are written one field per line: the wiki's markers read them
//! (`wiki/RULES.md`).
use super::everyday::KIND_COUNT;
use super::network::PERIODS;

/// Purposes as the demand results split them (demand.worker.ts `purposeParts`).
pub const PURPOSES: usize = 9;
pub const WORK: usize = 0;
pub const LONGER: usize = 8;
/// The part of a longer trip's ordinary draw, its destination's holiday extra left out, that is a holiday all
/// the same: inside a country, across a border (judgement, notes/T-7842.md "The rule").
pub const HOLIDAY_B: [f64; 2] = [0.25, 0.40];
/// The purpose index of an everyday kind (`TABLE`'s row).
pub const fn everyday(kind: usize) -> usize {
    1 + kind
}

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

/// How a purpose's everyday outings cross a zone line (`cross.rs`, docs/zones.md 3).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cross {
    /// None do: commutes and longer trips cross as their own layers, and an attraction keeps its
    /// site's own total.
    No,
    /// Drawn over every pack's zones from the home end (`cross::run`).
    Homes,
    /// Drawn from the activity site, its enrollment the budget.
    Site,
    /// The airport's own draw of its people outside the pack (`cross::airport_draw`).
    Airport,
}

/// The everyday kinds whose `cross` is one of `ways`, in kind order; `N` is `count_crossing(ways)`.
pub const fn kinds_crossing<const N: usize>(ways: &[Cross]) -> [usize; N] {
    let mut v = [0; N];
    let (mut k, mut n) = (0, 0);
    while k < KIND_COUNT {
        if crosses(k, ways) {
            v[n] = k;
            n += 1;
        }
        k += 1;
    }
    assert!(n == N);
    v
}
pub const fn count_crossing(ways: &[Cross]) -> usize {
    let (mut k, mut n) = (0, 0);
    while k < KIND_COUNT {
        n += crosses(k, ways) as usize;
        k += 1;
    }
    n
}
const fn crosses(kind: usize, ways: &[Cross]) -> bool {
    let mut i = 0;
    while i < ways.len() {
        if ways[i] as u8 == ev(kind).cross as u8 {
            return true;
        }
        i += 1;
    }
    false
}

/// A Saturday's and a Sunday's period shares, in `PERIOD_HOURS` order; `None`: the weekday's.
pub type DayShares = [Option<[f32; PERIODS]>; 2];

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
    /// Fraction using the fan choice model (docs/demand-rules.md M129).
    pub fan_share: f32,
    /// The car's weight in its mode choice (time, money and parking alike).
    pub car_mul: f32,
    /// A Saturday's and a Sunday's trips per weekday's (`days.rs`: NHTS 2017; airport TSA 2025).
    pub day_rate: [f32; 2],
    /// An away day's trips per Sunday's (T-264, notes/T-264.md). Not in the average day.
    pub away: f32,
    /// T-5958: a Saturday's and a Sunday's lean towards touristy places (`days::tour_tilt`): a pair's
    /// trips are times `1 + tilt x (t_a + t_b)`, each end's touristiness 0-1 (`Zone::tour`).
    pub day_tour: [f32; 2],
    /// A Saturday's and a Sunday's period shares, outward (as `out`) and return (`days.rs`).
    pub day_out: DayShares,
    pub day_ret: DayShares,
    pub cross: Cross,
}

/// What an everyday outing is unless its row says otherwise. T-3892 (Anita, 2026-11-20: "slightly
/// increase ... broaden them to all types, maybe half as much for work or medical or airport"):
/// 15% of every purpose's trips are ferry fans, half that for work, airport and medical trips. An
/// away day's local outings are 0.7 of a Sunday's, with people gone home (T-264).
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
    day_rate: [1.0, 1.0],
    away: 0.7,
    day_tour: [0.0, 0.0],
    day_out: [None, None],
    day_ret: [None, None],
    cross: Cross::Homes,
};

/// Commutes (`api.rs`). Judgement after US travel-survey commute start times; notes/T-026.md.
pub const WORK_ROW: Purpose = Purpose {
    key: "work",
    out: [0.70, 0.12, 0.06, 0.04, 0.08],
    ret: [0.02, 0.18, 0.58, 0.16, 0.06],
    fan_share: 0.075,
    day_rate: [0.37, 0.24],
    away: 1.0,
    day_out: [Some([0.586, 0.150, 0.115, 0.063, 0.086]), Some([0.483, 0.177, 0.117, 0.127, 0.096])],
    day_ret: [Some([0.040, 0.184, 0.371, 0.304, 0.101]), Some([0.051, 0.163, 0.359, 0.267, 0.160])],
    cross: Cross::No,
    ..OUTING
};
pub const ERRANDS_ROW: Purpose = Purpose {
    key: "errands",
    out: [0.10, 0.55, 0.30, 0.04, 0.01],
    ret: [0.06, 0.49, 0.36, 0.08, 0.01],
    rate: 0.3,
    decay_m: 1000.0,
    central: true,
    day_rate: [1.39, 1.05],
    day_out: [Some([0.110, 0.623, 0.228, 0.031, 0.008]), Some([0.082, 0.643, 0.232, 0.035, 0.008])],
    day_ret: [Some([0.070, 0.572, 0.283, 0.067, 0.008]), Some([0.060, 0.599, 0.271, 0.065, 0.005])],
    ..OUTING
};
pub const SOCIAL_ROW: Purpose = Purpose {
    key: "social",
    out: [0.05, 0.35, 0.42, 0.17, 0.01],
    ret: [0.02, 0.25, 0.43, 0.27, 0.03],
    rate: 0.2,
    decay_m: 1000.0,
    central: true,
    day_rate: [1.54, 1.67],
    day_out: [Some([0.059, 0.440, 0.335, 0.160, 0.006]), Some([0.096, 0.516, 0.276, 0.108, 0.004])],
    day_ret: [Some([0.016, 0.310, 0.395, 0.221, 0.058]), Some([0.014, 0.456, 0.368, 0.147, 0.015])],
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
    day_rate: [0.11, 0.06],
    cross: Cross::Site,
    ..OUTING
};
pub const UNIVERSITY_ROW: Purpose = Purpose {
    key: "university",
    out: [0.65, 0.27, 0.07, 0.009, 0.001],
    ret: [0.04, 0.42, 0.42, 0.11, 0.01],
    rate: 0.8,
    decay_m: 3500.0,
    draw: Draw::Site,
    day_rate: [0.30, 0.14],
    cross: Cross::Site,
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
    car_mul: 1.5,
    few: true,
    fan_share: 0.075,
    day_rate: [0.92, 1.11],
    away: 1.0,
    cross: Cross::Airport,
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
    day_rate: [0.30, 0.18],
    ..OUTING
};
/// T-263: each attraction's visits (`everyday::attraction_visits`), at social's timing, any day (notes/T-263.md);
/// the chance halves every 5 km. An away day has visitors in town.
pub const ATTRACTIONS_ROW: Purpose = Purpose {
    key: "attractions",
    out: SOCIAL_ROW.out,
    ret: SOCIAL_ROW.ret,
    rate: 1.0,
    decay_m: 7213.0,
    draw: Draw::Spread,
    few: true,
    day_rate: SOCIAL_ROW.day_rate,
    away: 1.5,
    day_out: SOCIAL_ROW.day_out,
    day_ret: SOCIAL_ROW.day_ret,
    cross: Cross::No,
    ..OUTING
};
/// A week's longer trips in the weekday units used to fit the market.
pub const LONGER_WEEK: f32 = 8.17;

/// The regional market's longer trips (`intercity.rs`): one share for both ways.
pub const LONGER_ROW: Purpose = Purpose {
    key: "longer",
    out: [0.30, 0.35, 0.20, 0.10, 0.05],
    fan_share: 0.0,
    day_rate: [1.40, 1.30],
    away: 1.0,
    // (T-1374's `TOUR_LEAN` strength, a game choice: only the market's pairs have touristy ends)
    day_tour: [0.5, 0.5],
    day_out: [Some([0.166, 0.314, 0.196, 0.295, 0.029]), Some([0.133, 0.394, 0.285, 0.166, 0.022])],
    cross: Cross::No,
    ..OUTING
};

pub const TABLE: [Purpose; PURPOSES] =
    [WORK_ROW, ERRANDS_ROW, SOCIAL_ROW, SCHOOL_ROW, UNIVERSITY_ROW, AIRPORT_ROW, MEDICAL_ROW, ATTRACTIONS_ROW, LONGER_ROW];

/// Everyday kinds (`everyday` gives a kind's row).
pub const ERRANDS: usize = 0;
pub const SOCIAL: usize = 1;
pub const SCHOOL: usize = 2;
pub const UNIVERSITY: usize = 3;
pub const AIRPORT: usize = 4;
pub const MEDICAL: usize = 5;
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
        let kinds = [(ERRANDS, "errands"), (SOCIAL, "social"), (SCHOOL, "school"), (UNIVERSITY, "university"), (AIRPORT, "airport"), (MEDICAL, "medical"), (ATTRACTION, "attractions")];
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

    /// docs/demand-rules.md "Calendar" (M20, M40, M45, M46): the numbers on the page are the ones in `TABLE`.
    #[test]
    fn the_pages_tables_are_these_rows() {
        let page = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/demand-rules.md")).unwrap().replace("\r\n", "\n");
        // a table's rows by their first cell, each other cell's numbers split at " / "
        let table = |heading: &str| -> std::collections::BTreeMap<String, Vec<Vec<f32>>> {
            let from = page.split_once(&format!("#### {heading}\n")).expect("the heading").1;
            let rows = from[..from.find("\n#").unwrap()].lines().filter(|l| l.starts_with("| ")).skip(1);
            rows.map(|l| {
                let mut cells = l.trim_matches(['|', ' ']).split(" | ");
                let name = cells.next().unwrap().to_string();
                (name, cells.map(|c| c.trim_end_matches('%').split(" / ").map(|x| x.parse().unwrap()).collect()).collect())
            })
            .collect()
        };
        let same = |name: &str, page: Vec<f32>, code: &[f32]| {
            assert!(page.len() == code.len() && page.iter().zip(code).all(|(a, b)| (a - b).abs() < 1e-5), "{name}: the page has {page:?}, the code {code:?}");
        };
        // the rows' names in the share tables, out and home, and in the day rates
        let names = [
            ("To work", "Home from work", "Work"), ("Errands, out", "Errands, home", "Errands"),
            ("Social outings and attractions, out", "Social outings and attractions, home", "Social outings and attractions"),
            ("To school", "Home from school", "School"), ("To university", "Home from university", "University"),
            ("To the airport", "From the airport", "Airport"), ("Medical visits, out", "Medical visits, home", "Medical visits"),
            ("Social outings and attractions, out", "Social outings and attractions, home", "Social outings and attractions"),
            ("Longer trips", "", "Longer trips"),
        ];
        let (weekday, weekend, rates) = (table("Weekday shares by period"), table("Weekend shares by period"), table("Day rates by purpose"));
        assert_eq!((weekday.len(), weekend.len(), rates.len()), (15, 7, 8), "every row is one below");
        for (p, (out, home, rate)) in TABLE.iter().zip(names) {
            same(rate, rates[rate].concat(), &p.day_rate);
            for (name, week, days) in [(out, p.out, p.day_out), (home, p.ret, p.day_ret)].into_iter().filter(|x| !x.0.is_empty()) {
                let part = |cells: &[Vec<f32>], k: usize| cells.iter().map(|c| c[k] / 100.0).collect::<Vec<_>>();
                same(name, part(&weekday[name], 0), &week);
                assert_eq!(weekend.contains_key(name), days[0].is_some(), "{name}");
                for (k, day) in days.iter().enumerate() {
                    if let Some(day) = day {
                        same(name, part(&weekend[name], k), day);
                    }
                }
            }
        }
        // a draw that falls by e every `decay_m` halves every ln 2 of it
        let km = |k: usize| (ev(k).decay_m * std::f32::consts::LN_2 / 100.0).round() / 10.0;
        assert_eq!(km(ERRANDS), km(SOCIAL));
        let rule = format!("halves every {} km for errands and social outings, {} km for school, {} km for medical visits and {} km for university.", km(ERRANDS), km(SCHOOL), km(MEDICAL), km(UNIVERSITY));
        assert!(page.contains(&rule), "M20 does not say: {rule}");
    }

    /// Slot and kind numbers are written into .cross_everyday.json and the market packs, so a row
    /// change that moves them must be a decision, with the files rebuilt.
    #[test]
    fn crossing_lists_are_the_file_format() {
        use super::super::cross::{AIR_SLOT, CROSS, SITE_KINDS};
        use super::super::intercity::{E_AIRPORT, E_CROSS};
        assert_eq!(CROSS, [0, 1, 2, 3, 5]);
        assert_eq!(SITE_KINDS, [2, 3, 4]);
        assert_eq!(AIR_SLOT, 5);
        assert_eq!(E_CROSS, [0, 1, 2, 3, 4, 5]);
        assert_eq!(E_AIRPORT, 4);
    }

    /// The app's copy of the table (T-6042): a generated file, so the app has the keys as
    /// TypeScript literal types at compile time and on the main thread before any WASM loads
    /// (DECISIONS.md, Demand).
    const TS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../app/src/game/purposeTable.ts");

    fn render_ts() -> String {
        use super::super::everyday::AIR_REACH_MAX_M;
        use super::super::intercity::E_CROSS;
        let list = |v: &[f32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        let keys = TABLE.iter().map(|p| format!("\"{}\"", p.key)).collect::<Vec<_>>().join(", ");
        let cross = E_CROSS.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(", ");
        let holiday = format!("{}, {}", HOLIDAY_B[0], HOLIDAY_B[1]);
        let days = TABLE
            .iter()
            .map(|p| {
                let by_day = |s: DayShares| s.iter().map(|d| d.map_or("null".to_string(), |s| format!("[{}]", list(&s)))).collect::<Vec<_>>().join(", ");
                format!(
                    "  {}: {{ out: [{}], ret: [{}], dayRate: [{}], dayOut: [{}], dayRet: [{}], away: {} }},\n",
                    p.key, list(&p.out), list(&p.ret), list(&p.day_rate), by_day(p.day_out), by_day(p.day_ret), p.away
                )
            })
            .collect::<String>();
        format!(
            "// Written from sim/src/demand/purpose.rs `TABLE` by its test `write_purpose_table`; edit the rows there\n\
             // (`purpose_table_file_is_current` fails while this file is out of step with them).\n\n\
             /** Trip purposes in the sim's order (`day_factors()`, the demand results): work, the everyday kinds, the longer trips. */\n\
             export const PURPOSE_KEYS = [{keys}] as const;\n\n\
             /** The everyday kinds whose outings cross zone lines, in the order of `IntercityApi.selection`'s blocks (`E_CROSS`). */\n\
             export const CROSS_KINDS = [{cross}] as const;\n\n\
             export const LONGER_WEEK = {LONGER_WEEK};\n\n\
             /** The part of a longer trip's ordinary draw that is a holiday: inside a country, across a border. */\nexport const HOLIDAY_B = [{holiday}] as const;\n\n\
             /** The farthest an airport draws its trips from, metres. */\nexport const AIR_REACH_MAX_M = {AIR_REACH_MAX_M};\n\n\
             /** By purpose: a weekday's outward and return period shares, a Saturday's and a Sunday's trips per weekday's and\n \
             * their outward and return shares (null: the weekday's), an away day's trips per Sunday's. The longer trips' two\n \
             * ways share `out`, so their `ret` is all zeros. */\n\
             export const PURPOSE_DAYS = {{\n{days}}} as const;\n"
        )
    }

    #[test]
    #[ignore]
    fn write_purpose_table() {
        std::fs::write(TS_PATH, render_ts()).unwrap();
    }

    #[test]
    fn purpose_table_file_is_current() {
        let file = std::fs::read_to_string(TS_PATH).unwrap_or_default().replace("\r\n", "\n");
        assert!(file == render_ts(), "app/src/game/purposeTable.ts is out of step with TABLE: run agent_cargo.py test --demand write_purpose_table -- --ignored");
    }
}
