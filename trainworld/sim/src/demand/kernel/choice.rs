use super::*;

// ---------------------------------------------------------------------------------------------
// The train, walking or the car for one pair of places inside a zone. The outings (everyday.rs) and
// the trip explorer (trip.rs) call `in_zone_choice`; the commutes' loop (`mode_choice`) takes the
// same steps eight pairs at a time, and `pair_choice_reproduces_mode_choice` holds the two together.

/// A station as the tables of station pairs number it.
#[derive(Clone, Copy)]
pub struct EndStation {
    pub st: u32,
    /// its slot in the skims (`Skims::slot`)
    pub slot: u32,
    /// its place (`Places`), what `FanCosts` goes by; not read without fans
    pub at: u32,
}

/// The stations one end of a pair reaches: a run of its subzone's access entries.
#[derive(Clone, Copy)]
pub struct ChoiceEnd<'a> {
    pub st: &'a [EndStation],
    /// each one's weight, exp(-theta (its perceived way - `min`))
    pub w: &'a [f32],
    /// the cheapest perceived way to one
    pub min: f32,
    /// each one's way as the walking rule counts it (`walked`)
    pub walk: &'a [f32],
    /// for the walking rule, at least the most a trip takes on this side of the ride: at the start
    /// up to its last station, at the end from it (infinite: not known)
    pub most: f32,
}

/// One pair of places, and whose trip it is: what a commute and an outing differ in is all here.
pub struct ChoiceIn<'a> {
    pub p: &'a Params,
    pub sk: &'a Skims,
    /// `rides_back`'s where the trip takes its way home for granted; empty for an outing inside a zone, which
    /// chooses each way by itself
    pub way_back: &'a [u32],
    /// the distance band's scale and offset (`Params::band`)
    pub band: (f32, f32),
    pub start: ChoiceEnd<'a>,
    pub end: ChoiceEnd<'a>,
    /// walking the whole way: metres as the walking rule compares them, and its perceived cost
    pub walk_on: f32,
    pub walk_cost: f32,
    /// T-2214: the two ends are on two land parts: rail is the only way, with no walk to compare with
    pub apart: bool,
    /// the car to a driver who parks free, what a paid space adds, and the share who park free,
    /// with the purpose's weight on the car
    pub road: f32,
    pub paid: f32,
    pub free: f32,
    /// the ferry fans' costs and their share of the trips
    pub fans: Option<&'a FanCosts>,
    pub fan_share: f32,
    /// Whether the fans choose as everyone does where the walking rule refuses over half their
    /// weight but not over half of everyone's, as the commutes' lanes have to (f32 rounding).
    pub fans_as_all: bool,
}

/// The lists `in_zone_choice` fills, kept from pair to pair: by station pair, start entry by start
/// entry, but for `kept`.
#[derive(Default)]
pub struct ChoiceBuf {
    /// weight
    pub c: Vec<f32>,
    /// exp of the ride's cost
    pub e: Vec<f32>,
    /// the same for a fan; filled where the choice has fans
    pub fan_e: Vec<f32>,
    /// per start entry, a bit per end entry the walking rule keeps
    kept: Vec<u32>,
}

impl ChoiceBuf {
    /// Whether the walking rule keeps start entry `i` to end entry `j`.
    #[inline(always)]
    pub fn keep(&self, i: usize, j: usize) -> bool {
        self.kept[i] >> j & 1 != 0
    }
}

pub struct ChoiceOut {
    /// rail's share of the trips, and with the fare `FARE_D_MIN` dearer
    pub pr: f32,
    pub prd: f32,
    /// The station pairs' weight: all of them, those the walking rule keeps, and those at the fans'
    /// exps.
    pub all: f32,
    pub sum: f32,
    sum_f: f32,
    /// whether the walking rule keeps any
    pub kept: bool,
    /// the walk tier's share of the trips (`Params::tier_at`), 0 where it does not ride
    pub tier: f32,
    /// what rail costs an ordinary rider, and the walk tier
    pub rail: f32,
    pub rail_all: f32,
    /// of the trips: the walk tier's rail riders; and rail's share among everyone but the fans, and
    /// among the fans
    pub pr_t: f32,
    pr0: f32,
    pf: f32,
    /// the fans' share, 0 where no ferry is their way
    pub fan_share: f32,
}

impl ChoiceOut {
    /// Of `x` trips, the rail riders per unit of a station pair's weight: everyone but the fans and
    /// the walk tier, on the pairs kept; the fans, on the same at their exps; the walk tier, on
    /// every pair.
    #[inline(always)]
    pub fn rates(&self, x: f32) -> [f32; 3] {
        [
            if self.kept { x * (1.0 - self.fan_share) * (self.pr0 - self.pr_t) / self.sum } else { 0.0 },
            if self.fan_share > 0.0 { x * self.fan_share * (self.pf - self.pr_t) / self.sum_f } else { 0.0 },
            if self.pr_t > 0.0 { x * self.pr_t / self.all } else { 0.0 },
        ]
    }
    /// The part of the trips' rail riders on start entry `i` to end entry `j`; by the pairs' weight
    /// alone where rail is offered and nobody takes it.
    pub fn pair_share(&self, c: &ChoiceIn, buf: &ChoiceBuf, i: usize, j: usize) -> f32 {
        let at = i * c.end.st.len() + j;
        let [m, f, t] = if self.pr > 0.0 { self.rates(1.0 / self.pr) } else { [if self.kept { 1.0 / self.sum } else { 0.0 }, 0.0, 0.0] };
        let mut x = t * buf.c[at];
        if buf.keep(i, j) {
            x += m * buf.c[at];
            if f > 0.0 {
                x += f * c.start.w[i] * c.end.w[j] * buf.fan_e[at];
            }
        }
        x
    }
}

/// Inlined, its lists outside the pair loop: the outings' pass spends most of its time here.
#[inline(always)]
pub fn in_zone_choice(c: &ChoiceIn, buf: &mut ChoiceBuf) -> ChoiceOut {
    let (p, sk) = (c.p, c.sk);
    let (a, b) = (c.start, c.end);
    let (th, off) = c.band;
    let nb = b.st.len();
    // every station pair's weight, and their sum as with the walking rule off
    buf.c.clear();
    buf.e.clear();
    for x in a.st {
        let row = &sk.r[x.st as usize][..];
        // (boarding and alighting at one station is no rail trip: `ExpRows`' zero diagonal)
        buf.e.extend(b.st.iter().map(|y| if y.st == x.st || !rides_back(c.way_back, x.st as usize, y.st as usize) { f32::INFINITY } else { row.get(y.slot as usize).copied().unwrap_or(f32::INFINITY) }));
    }
    // (every exp taken, then kept or zeroed: with a branch around it the load was 8% slower)
    for e in buf.e.iter_mut() {
        let x = fast_exp(-th * (*e - off));
        *e = if e.is_finite() { x } else { 0.0 };
    }
    let mut all = 0.0;
    let mut es = buf.e.iter();
    for &wa in a.w {
        for &wb in b.w {
            let c = wa * wb * *es.next().unwrap();
            all += c;
            buf.c.push(c);
        }
    }
    buf.kept.clear();
    buf.kept.resize(a.st.len(), u32::MAX);
    debug_assert!(nb <= 32);
    let mut sum = all;
    // the refused pairs' weight, where it is more than a sliver
    let mut refused = 0.0f32;
    // T-1059: station pairs taking longer than walking there are no option, looked up once into a
    // bit per pair (T-2307)
    if a.most + b.most > c.walk_on && !c.apart && p.walk_rule_at(c.walk_on) {
        // T-2324: the refused pairs' bits first, with no branch on each pair (refusals are common
        // and come unpredictably), then the sums where any is
        let mut any = 0u32;
        for ((from, &x), m) in a.st.iter().zip(a.walk).zip(buf.kept.iter_mut()) {
            if x + sk.walk_max[from.st as usize] as f32 + b.most <= c.walk_on {
                continue;
            }
            let row = &sk.walk[from.st as usize][..];
            let mut r = 0u32;
            for (j, (to, &y)) in b.st.iter().zip(b.walk).enumerate() {
                r |= (!walk_ok(x, row.get(to.slot as usize).copied().unwrap_or(u16::MAX), y, c.walk_on) as u32) << j;
            }
            *m = !r;
            any |= r;
        }
        if any != 0 {
            // T-2307: a sliver refused is let be (`WALK_SLIVER`); each sum in the pairs' order, a 0
            // added for each pair the other takes
            let (mut kept, mut bad) = (0.0f32, 0.0f32);
            for (&m, cs) in buf.kept.iter().zip(buf.c.chunks_exact(nb)) {
                for (j, &c) in cs.iter().enumerate() {
                    let k = (m >> j & 1) as f32;
                    kept += c * k;
                    bad += c * (1.0 - k);
                }
            }
            if bad > WALK_SLIVER * all {
                sum = kept;
                refused = bad;
            } else {
                buf.kept.fill(u32::MAX);
            }
        }
    }
    // T-3888: the walk tier rides where the rule keeps no pair too
    let t = if c.apart || all < 1e-30 { 0.0 } else { p.tier_at(c.walk_cost) };
    let kept = sum >= 1e-30;
    let mut out = ChoiceOut { pr: 0.0, prd: 0.0, all, sum, sum_f: sum, kept, tier: t, rail: f32::INFINITY, rail_all: f32::INFINITY, pr_t: 0.0, pr0: 0.0, pf: 0.0, fan_share: 0.0 };
    if !kept && t == 0.0 {
        return out;
    }
    // T-2196: the fans' sum, where a ferry is the fans' cheaper way between any of the pair's
    // stations; elsewhere they choose as everyone does
    let any_of = |end: &ChoiceEnd, on: &[bool]| end.st.iter().any(|x| on[x.at as usize]);
    if let Some(fc) = c.fans.filter(|fc| kept && c.fan_share > 0.0 && any_of(&a, &fc.row) && any_of(&b, &fc.col)) {
        let mut any = false;
        let mut refused_f = 0.0f32;
        buf.fan_e.clear();
        for (i, (from, &wa)) in a.st.iter().zip(a.w).enumerate() {
            for (j, (to, &wb)) in b.st.iter().zip(b.w).enumerate() {
                let at = from.at as usize * fc.width() + to.at as usize;
                let er = buf.e[i * nb + j];
                let (by, keep) = (fc.via[at] != NO_FAN, buf.keep(i, j));
                let e = if by && (keep || c.fans_as_all) { fast_exp(-th * (fc.cost[at] - off)) } else { er };
                if !keep {
                    refused_f += wa * wb * e;
                } else if by {
                    any = true;
                    out.sum_f += wa * wb * (e - er);
                }
                buf.fan_e.push(e);
            }
        }
        let as_all = c.fans_as_all && refused <= 0.5 * all && refused_f > out.sum_f;
        if any && !as_all {
            out.fan_share = c.fan_share;
        }
    }
    let (road, paid, free) = (c.road, c.paid, c.free);
    let rail = if kept { a.min + b.min + p.fare_min - fast_ln(sum) / th + off } else { f32::INFINITY };
    let rail_all = if t > 0.0 { a.min + b.min + p.fare_min - fast_ln(all) / th + off } else { rail };
    let bt = p.mode_beta(road);
    let uw = bt * (road - c.walk_cost) + p.asc_walk();
    let choice = |rail: f32| {
        if c.apart {
            return (p.bound_share(rail, road, paid, free), p.bound_share(rail + FARE_D_MIN, road, paid, free));
        }
        let util = bt * (road - rail) + p.asc_rail;
        let pr = p.tier_choice(t, kept, util, uw, bt, paid, free, rail, rail_all, road);
        let prd = p.tier_choice(t, kept, util - bt * FARE_D_MIN, uw, bt, paid, free, rail + FARE_D_MIN, rail_all + FARE_D_MIN, road);
        (pr, prd)
    };
    // T-3888: the walk tier's part of the rail share, on every pair
    if t > 0.0 {
        out.pr_t = t * p.ratio_mix(rail_all, road, paid, free);
    }
    (out.rail, out.rail_all) = (rail, rail_all);
    (out.pr, out.prd) = choice(rail);
    out.pr0 = out.pr;
    if out.fan_share > 0.0 {
        // the fans' rail share beside everyone else's
        let fs = out.fan_share;
        let (pf, pdf) = choice(a.min + b.min + p.fare_min - fast_ln(out.sum_f) / th + off);
        out.pf = pf;
        out.pr = (1.0 - fs) * out.pr0 + fs * pf;
        out.prd = (1.0 - fs) * out.prd + fs * pdf;
    }
    out
}
