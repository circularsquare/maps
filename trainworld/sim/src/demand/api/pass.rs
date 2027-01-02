//! A period's parameters and kernel network, and one mode choice and assignment pass on it.

use super::*;
use crate::demand::network::LineKind;

impl DemandApi {
    pub(crate) fn params(&self, q: usize) -> Params {
        let (h0, h1) = PERIOD_HOURS[q];
        Params {
            period: q,
            period_share: TO_WORK[q] + TO_HOME[q],
            period_hours: (h1 - h0) as f32,
            peak_hour_factor: PEAK_HOUR_FACTOR[q],
            ..self.base.clone()
        }
    }

    /// The kernel's network for period `q`: that period's demand level's run times, and every
    /// period's headway (a line with no trains in a period has an infinite headway, so nobody
    /// boards it, and keeps its route nodes so results line up across periods).
    pub(crate) fn period_net(svc: &Service, q: usize) -> Network {
        let nl = svc.cars.len();
        let mut net = Network {
            plane: svc.plane,
            st_x: svc.st_x.clone(),
            st_y: svc.st_y.clone(),
            line_name: vec![String::new(); nl],
            line_off: svc.line_off.clone(),
            line_stops: svc.stops.clone(),
            hop_min: vec![0.0; svc.stops.len()],
            hop_back: vec![0.0; svc.stops.len()],
            line_speed_kmh: vec![0.0; nl],
            line_headway_min: vec![],
            line_seats: Vec::with_capacity(nl),
            line_rated: Vec::with_capacity(nl),
            line_crush: Vec::with_capacity(nl),
            st_group: svc.group.clone(),
            stop_x: svc.stop_xy.iter().step_by(2).copied().collect(),
            stop_y: svc.stop_xy.iter().skip(1).step_by(2).copied().collect(),
            line_on: svc.on.clone(),
            span: svc.span.clone(),
            gap_f: svc.gaps.clone(),
            stay_s: svc.stay_s.clone(),
            rn_island: svc.islands.clone(),
            st_ups: svc.ups.clone(),
            st_passage: svc.passages.clone(),
            st_apart: svc.apart.clone(),
            catches: svc.catches.clone(),
            st_bus: svc.st_bus.clone(),
            st_tram: svc.st_tram.clone(),
            back_stops: svc.back.clone(),
            line_kind: svc.kind.clone(),
            stop_street: svc.street.clone(),
            bus_walks: svc.fold.as_ref().and_then(|f| f.walks.clone()),
        };
        for l in 0..nl {
            let cars = svc.cars[l];
            let crush = cars * CRUSH_PER_CAR;
            let (seats, rated) = if net.line_kind.get(l) == Some(&LineKind::Cable) {
                (crush, crush)
            } else {
                (cars * SEATS_PER_CAR, cars * RATED_PER_CAR)
            };
            net.line_seats.push(seats);
            net.line_rated.push(rated);
            net.line_crush.push(crush);
            let (a, b) = (svc.line_off[l] as usize, svc.line_off[l + 1] as usize);
            let n = b - a;
            let o = TIMES_PER_STOP * a;
            for k in 0..n {
                net.hop_min[a + k] = svc.times[o + q * n + k] / 60.0;
                net.hop_back[a + k] = svc.times[o + (PERIODS + q) * n + k] / 60.0;
            }
            let hw: [f32; PERIODS] = std::array::from_fn(|p| {
                let t = svc.tph[l][p];
                if t > 0.0 { 60.0 / t } else { f32::INFINITY }
            });
            net.line_headway_min.push(hw);
        }
        net
    }

    /// Mode choice and assignment for one period on the graph as it stands (free flow, or with
    /// the crowding factors already set). Returns the rail trips (both directions), the walk
    /// trips rail took, the loads, the pairs, the rail trips by place and (T-1300) the rail trips'
    /// fare sensitivity (`ModeOut::sense`). Adds the transfers into `xfer` when given (T-176).
    pub(super) fn pass(&self, g: &Graph, p: &Params, q: usize, xfer: Option<(&XferIndex, &mut [f32])>) -> (f64, f64, Loads, u64, SubOut, FareSense, LenOut) {
        let sz = self.sz.as_ref().unwrap();
        // the strategies are shared with the other populations on the same service (T-119)
        let (mo, l, od_sub) = with_skims(g, p, &self.want, |sk| {
            // the access stations, and the ports while any line is a ferry
            let ferry = self.ferry_lines();
            let pl = self.places(g, ferry);
            let way_back = &self.svc().way_back;
            // T-3892: the ferry fans' costs, only while any line is a ferry
            let fans = if ferry.is_empty() { None } else { CommuteFans::new(g, p, sk, ferry, &pl, way_back, |x| sk.slot[x] != u32::MAX) };
            let mut mo = mode_choice(&self.z, &self.gr, sz, sk, &pl, way_back, p, &self.nr, fans.as_ref());
            // the trips home: the same station pairs reversed
            let s = pl.len();
            let (w, h) = (TO_WORK[q], TO_HOME[q]);
            let fw = w / (w + h);
            let fh = h / (w + h);
            let mut od = std::mem::take(&mut mo.od);
            // the fans on a ferry: their station pairs in the views, their rides to and from the
            // ports in the assignment
            let (od_sub, rides) = match fans.as_ref() {
                None => (self.compact_od(&od, &pl), vec![]),
                Some(cf) => {
                    let mut both = od.clone();
                    for (o, &f) in both.iter_mut().zip(&mo.od_fan) {
                        *o += f;
                    }
                    let sub = self.compact_od(&both, &pl);
                    drop(both);
                    let rides = cf.route_all(&mo.od_fan, &mut od);
                    (sub, rides)
                }
            };
            mo.od_fan = vec![];
            for a in 0..s {
                for t in a + 1..s {
                    let (x, y) = (od[a * s + t], od[t * s + a]);
                    od[a * s + t] = fw * x + fh * y;
                    od[t * s + a] = fw * y + fh * x;
                }
            }
            let rides = fans.as_ref().map(|cf| cf.both_ways(&rides, fw, fh, &mut od));
            let mut l = assign_od(g, sk, &pl, &od, xfer);
            if let (Some(cf), Some(r)) = (fans.as_ref(), rides.as_ref()) {
                cf.add_rides(g, r, &mut l);
            }
            (mo, l, od_sub)
        });
        let sub = SubOut {
            rail_home: mo.rail_by_sub,
            rail_work: mo.rail_to_sub,
            walk_lost_home: mo.walk_lost_by_sub,
            walk_lost_work: mo.walk_lost_to_sub,
            unr_lost_home: mo.unr_lost_by_sub,
            unr_lost_work: mo.unr_lost_to_sub,
            acc_home: mo.acc_home,
            acc_work: mo.acc_work,
            od: od_sub,
        };
        (mo.rail, mo.rail_walk, l, mo.pairs, sub, mo.sense, mo.len)
    }

    pub(crate) fn ferry_lines(&self) -> &[LineKind] {
        let kind = &self.svc().kind;
        if kind.contains(&LineKind::Ferry) { kind } else { &[] }
    }

    pub(crate) fn places(&self, g: &Graph, ferry: &[LineKind]) -> Places<'_> {
        if ferry.is_empty() {
            Places { st: self.od_st.as_slice().into(), at: self.od_at.as_slice().into() }
        } else {
            with_ports(g, ferry, &self.od_st)
        }
    }

    /// A station-pair table on `pl` over `od_st` only (`SubOut::od`).
    pub(crate) fn compact_od(&self, od: &[f32], pl: &Places) -> HalfTable {
        let k = self.od_st.len();
        let at: Vec<usize> = self.od_st.iter().map(|&a| pl.at[a as usize] as usize).collect();
        HalfTable::build(k * k, |i| od[at[i / k] * pl.len() + at[i % k]])
    }
}

impl SelectionView<'_> {
    /// `sub.od` at stations (a, t): 0 where either is in no access list.
    #[inline]
    pub(super) fn sub_od(&self, sub: &SubOut, a: usize, t: usize) -> f32 {
        let (i, j) = (self.od_at[a], self.od_at[t]);
        if i == u32::MAX || j == u32::MAX { 0.0 } else { sub.od.get(i as usize * self.od_st.len() + j as usize) }
    }
}
