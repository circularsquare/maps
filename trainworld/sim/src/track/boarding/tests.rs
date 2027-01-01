use super::*;
use crate::track::tests::{edge, headway_line, line, node, set_headway, station, world};

/// Riders in the overload tests below, written for a car of 160 at crush, scaled to today's (T-2186).
const X: f32 = (CRUSH_PER_CAR / 160.0) as f32;

/// T-3939: the stop times worked out where read are `rem_euclid(DAY)` to the bit, far into a game too.
#[test]
fn day_rem_is_rem_euclid_to_the_bit() {
    let mut seed = 12345u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut xs = vec![0.0, -0.0, 1e-300, DAY, -1.0, -DAY * 3.5, 1e15, 2e15];
    for d in [1.0, 2.0, 3.0, 7.0, 1240.0, 11574.0] {
        let c = d * DAY;
        for e in [0.0, 1e-9, 1e-6, 1e-3, 0.5] {
            xs.extend([c + e, c - e, f64::from_bits(c.to_bits() + 1), f64::from_bits(c.to_bits() - 1)]);
        }
    }
    for _ in 0..200_000 {
        xs.push(next() * 1e9);
        xs.push(next() * 3.0 * DAY);
    }
    for x in xs {
        assert_eq!(day_rem(x).to_bits(), x.rem_euclid(DAY).to_bits(), "{x:e}");
    }
}

#[test]
fn ride_km_follows_the_alighting_shares() {
    // stops 0, 10, 20 and 120 km; half of whoever is aboard gets off at each middle stop
    let n = 4;
    let alpha: Vec<f64> = (0..PERIODS).flat_map(|_| [0.0, 0.5, 0.5, 1.0]).collect();
    let km = ride_km(&alpha, &seg_m(&[0.0, 10_000.0, 20_000.0, 120_000.0], n), n);
    let want = [10.0 + 0.5 * (10.0 + 0.5 * 100.0), 10.0 + 0.5 * 100.0, 100.0, 0.0];
    for p in 0..PERIODS {
        for k in 0..n {
            assert!((km[p * n + k] - want[k]).abs() < 1e-9, "{km:?}");
        }
    }
}

#[test]
fn shapes_keep_the_period_total_and_reach_the_busiest_hour() {
    for s in [Shape::Tent, Shape::Falling, Shape::Valley] {
        for hours in [4.0, 6.0] {
            let c = shape_strength(s, hours, 1.4);
            assert!((shape_cum(s, c, 1.0) - 1.0).abs() < 1e-12);
            // the busiest whole hour, against the mean hour
            let best = (0..(hours as usize))
                .map(|h| (shape_cum(s, c, (h as f64 + 1.0) / hours) - shape_cum(s, c, h as f64 / hours)) * hours)
                .fold(0.0f64, f64::max);
            assert!((best - 1.4).abs() < 1e-9, "{s:?} {hours}: {best}");
        }
    }
    // the rate is the derivative of the cumulative curve
    let a = Arrivals::new([1000.0, 600.0, 900.0, 300.0, 50.0], &[1.4, 1.15, 1.4, 1.3, 1.5]);
    for t in [7.2 * 3600.0, 13.0 * 3600.0, 21.5 * 3600.0, 2.0 * 3600.0, 5.9 * 3600.0] {
        let d = (a.cum(t + 1.0) - a.cum(t - 1.0)) / 2.0;
        assert!((d - a.rate(t)).abs() < 1e-6, "{t}: {d} {}", a.rate(t));
    }
    assert!((a.cum(DAY) - a.cum(0.0) - 2850.0).abs() < 1e-9);
}

/// T-842b: a peak-only stop's riders arrive only while a train is due within their tolerance,
/// each period's total kept; a stop served all day arrives as before to the bit.
#[test]
fn masked_arrivals_keep_each_period_and_skip_the_gaps() {
    let per = [1000.0, 600.0, 900.0, 300.0, 50.0];
    let peak = [1.4, 1.15, 1.4, 1.3, 1.5];
    let every = |from: f64, to: f64| -> Vec<f64> { (0..).map(|i| from + 900.0 * i as f64).take_while(|&t| t <= to).collect() };
    let all = Arrivals::with_mask(per, &peak, span::stop_mask(&every(0.0, DAY - 1.0)));
    let plain = Arrivals::new(per, &peak);
    for t in [3.0, 7.2, 13.0, 21.5] {
        assert_eq!(all.cum(t * 3600.0).to_bits(), plain.cum(t * 3600.0).to_bits());
    }
    let mut deps = every(6.0 * 3600.0, 10.0 * 3600.0);
    deps.extend(every(16.0 * 3600.0, 20.0 * 3600.0));
    let a = Arrivals::with_mask(per, &peak, span::stop_mask(&deps));
    assert!((a.cum(DAY) - a.cum(0.0) - 2850.0).abs() < 1e-6);
    for (p, &(h0, h1)) in PERIOD_HOURS.iter().enumerate() {
        let got = a.cum(h1 * 3600.0) - a.cum(h0 * 3600.0);
        // the evening has no train within 6 h: its riders arrive as if unmasked
        assert!((got - per[p]).abs() < 1e-6, "period {p}: {got}");
    }
    // nobody arrives at 10:30 (5.5 h to the next train is past most tolerances; a few)
    assert!(a.rate(10.5 * 3600.0) < 0.2 * plain.rate(10.5 * 3600.0));
    assert!(a.rate(10.1 * 3600.0) < 0.05 * plain.rate(10.1 * 3600.0), "5.9 h to the next train");
    assert!(a.rate(15.8 * 3600.0) > plain.rate(15.8 * 3600.0), "the midday's riders arrive near its end");
    // within the tolerance ramp the share steps once a minute: one second either side of a step
    for t in [7.2 * 3600.0, 13.0 * 3600.0 + 30.0, 15.9 * 3600.0, 2.0 * 3600.0 + 30.0] {
        let d = (a.cum(t + 1.0) - a.cum(t - 1.0)) / 2.0;
        assert!((d - a.rate(t)).abs() < 1e-6, "{t}: {d} {}", a.rate(t));
    }
}

/// A - B - C, a line every 6 minutes at high demand.
fn setup(tph: f32) -> (crate::track::world::TrackWorld, u32) {
    setup_apart(tph, 3000.0)
}
fn setup_apart(tph: f32, m: f64) -> (crate::track::world::TrackWorld, u32) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, m, 0.0, 0);
    let c = node(&mut w, 2.0 * m, 0.0, 0);
    edge(&mut w, a, b, &[], 0).unwrap();
    edge(&mut w, b, c, &[], 0).unwrap();
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let l = headway_line(&mut w, &[a, b, c], [tph, tph / 2.0, tph / 4.0]);
    (w, l)
}

/// Riders boarding at A for C (run 0) and at C for A (run 1), `per_hour` an hour in every
/// period.
fn riders(l: u32, per_hour: [f32; PERIODS]) -> Vec<f32> {
    let mut v = vec![1.0; PERIODS]; // flat: the peak factor 1
    v.extend([l as f32, 3.0, 3.0]);
    v.extend([0.0; 2 * PERIODS]);
    for p in 0..PERIODS {
        let (h0, h1) = PERIOD_HOURS[p];
        let x = per_hour[p] * (h1 - h0) as f32;
        v.extend([x, 0.0, 0.0, x, 0.0, 0.0]); // board: run 0 at A, run 1 at C
        v.extend([0.0, 0.0, x, 0.0, 0.0, x]); // alight: run 0 at C, run 1 at A
    }
    v
}

#[test]
fn a_weekend_hour_reads_the_weekend_account() {
    // T-260, T-262: game day 1 is a Monday, days 6 and 7 Saturday and Sunday
    assert_eq!(day_kind_at(86400.0 + 7.0 * 3600.0), 0);
    assert_eq!(day_kind_at(5.0 * 86400.0 + 23.0 * 3600.0), 0);
    assert_eq!(day_kind_at(6.0 * 86400.0), 1);
    assert_eq!(day_kind_at(7.0 * 86400.0 + 3600.0), 2);
    assert_eq!(day_kind_at(8.0 * 86400.0), 0);
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    // before the weekend's riders, a weekend hour reads the weekday's
    let sat = 6.0 * 86400.0 + 8.0 * 3600.0;
    assert_eq!(b.kind_at(sat, l as usize), 0);
    b.set_riders_day(&riders(l, [100.0, 300.0, 200.0, 200.0, 50.0]), 1);
    assert_eq!(b.kind_at(sat, l as usize), 1);
    let mon = 8.0 * 86400.0 + 8.0 * 3600.0;
    let (h_sat, h_mon) = (b.hour(&w.net, &w.svc, sat), b.hour(&w.net, &w.svc, mon));
    // 8-9 in the morning peak: 500 an hour at each end on a weekday, 100 on Saturday
    assert!((arriving(&h_mon) / arriving(&h_sat) - 5.0).abs() < 0.01, "{} {}", arriving(&h_mon), arriving(&h_sat));
    assert_ne!(b.line_summary_day(&w.svc, l as usize, 1)[0], b.line_summary_day(&w.svc, l as usize, 0)[0]);

    // over midnight each train keeps the riders of its own day, on a line with a weekend timetable of its own whose first
    // night train leaves after midnight
    use crate::track::localtime::TimeZones;
    use crate::track::moves::Move;
    use crate::track::net::Weekend;
    use crate::track::world::Op;
    let (mut w, l) = setup(40.0);
    w.apply(Op::Weekend { id: l, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    b.set_riders_day(&riders(l, [100.0, 300.0, 200.0, 90.0, 20.0]), 1);
    // the hour that starts at Saturday's midnight, then with local time half an hour ahead one that starts at 23:30 on Friday
    for (shift, epoch) in [(0.0, 6.0 * DAY), (1800.0, 6.0 * DAY - 3600.0)] {
        w.net.time_zones = TimeZones::from_table(&[0.0, 120_000.0, 0.0, 0.0, shift / 3600.0]);
        w.svc.reshift(&w.net);
        assert_eq!(w.svc.lines[l as usize].shift, shift);
        let h = b.hour(&w.net, &w.svc, epoch);
        let trips = w.svc.trips(&w.net, epoch, epoch + 3600.0);
        let mut seen = [0, 0];
        for (t, drawn) in trips.iter().zip(trip_loads_of(&h)) {
            let kind = usize::from(t.draw + shift >= 6.0 * DAY);
            seen[kind] += 1;
            let ra = &b.accounts[kind][l as usize].as_ref().unwrap().runs[t.run as usize];
            let i = ra.find(t.draw + shift).unwrap_or_else(|| panic!("shift {shift}: day {kind} has no train for {t:?}"));
            let mut own = ra.load[i * 3..i * 3 + 2].to_vec();
            assert_eq!(b.trip_account(l, t.run as usize, t.draw, t.day).unwrap()[..2], own[..], "shift {shift}: {t:?}");
            if t.run == 1 {
                own.reverse();
            }
            assert_eq!(drawn, Some(own), "shift {shift}: {t:?}");
        }
        assert!(seen[0] > 0 && seen[1] > 0, "shift {shift}: trains of both days, {seen:?}");
    }

    // a line without weekend riders: Friday's trains keep their loads after midnight, Saturday's have none
    w.net.time_zones = TimeZones::default();
    w.svc.reshift(&w.net);
    b.set_riders_day(&riders(l + 1, [100.0, 300.0, 200.0, 90.0, 20.0]), 1);
    let sat = 6.0 * DAY;
    let h = b.hour(&w.net, &w.svc, sat);
    assert!(b.accounts[1][l as usize].is_none());
    let trips = w.svc.trips(&w.net, sat, sat + 3600.0);
    assert!(trips.iter().any(|t| t.draw < sat));
    for (t, load) in trips.iter().zip(trip_loads_of(&h)) {
        assert_eq!(load.is_some(), t.draw < sat, "{t:?}");
    }

    // a night's first trains leave some minutes before midnight, on the next day's timetable: its riders, before midnight and after
    let (mut w, l) = setup_apart(40.0, 45_000.0);
    w.apply(Op::Weekend { id: l, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    b.set_riders_day(&riders(l, [100.0, 300.0, 200.0, 90.0, 20.0]), 1);
    let boards = [0, 1].map(|kind| b.riders[kind][l as usize].as_ref().unwrap().board[0]);
    for epoch in [sat - 3600.0, sat] {
        let h = b.hour(&w.net, &w.svc, epoch);
        let mut early = 0;
        for (t, drawn) in w.svc.trips(&w.net, epoch, epoch + 3600.0).iter().zip(trip_loads_of(&h)) {
            // (the evening runs at Medium, the night at Low)
            let kind = usize::from(t.level as usize == LOW);
            early += usize::from(kind == 1 && (300.0..1200.0).contains(&(sat - t.draw)));
            let ra = &b.accounts[kind][l as usize].as_ref().unwrap().runs[t.run as usize];
            let i = ra.find(t.draw).unwrap_or_else(|| panic!("day {kind} has no train for {t:?}"));
            let mut own = ra.load[i * 3..i * 3 + 2].to_vec();
            assert_eq!(b.line_alight(&w.net, &w.svc, l as usize, t.run as usize, t.draw)[0], boards[kind] as f64, "{t:?}");
            if t.run == 1 {
                own.reverse();
            }
            assert_eq!(drawn, Some(own), "{t:?}");
        }
        assert!(early > 0, "a night train that left 5 to 20 minutes before midnight is drawn in the hour at {epoch}");
    }

    // moved trains keep their own day: Friday's last evening train one way 0.3 s after Saturday's first night train the
    // other way, and a night train moved out of the hours before midnight
    let trips = w.svc.trips(&w.net, sat - 3600.0, sat);
    let last = *trips.iter().filter(|t| t.run == 1 && t.day == 5).last().unwrap();
    let [night0, night1] = [0, 1].map(|r| *trips.iter().find(|t| t.run == r && t.day == 6).unwrap());
    let lat = w.svc.lattice(&w.net, l as usize).unwrap();
    let to = |t: &Trip, at: f64| Move::new(t.run, moves::key_of(t.dep, lat.shift + lat.lead), (at - t.dep) as f32, moves::MoveKind::Own, WEEKDAYS as u8);
    let (near, early) = (night0.draw + 0.3, sat - 9000.0);
    w.svc.set_eff(l as usize, vec![to(&last, near), to(&night1, early)]);
    for (run, at, day) in [(0, night0.draw, 6), (1, near, 5), (1, early, 6)] {
        assert_eq!(w.svc.trip_day(&w.net, l as usize, run, at), day, "run {run} leaving {} s before midnight", sat - at);
        assert_eq!(b.line_alight(&w.net, &w.svc, l as usize, run, at)[0], boards[day as usize - 5] as f64);
    }
}

/// Each trip's loads in an hour's array, on the two stretches of `setup`'s line in run 0's order.
fn trip_loads_of(h: &[f32]) -> Vec<Option<Vec<f32>>> {
    let loads = &h[5 + 2 * h[0] as usize..];
    h[5..5 + 2 * h[0] as usize].chunks(2).map(|c| (c[0] >= 0.0).then(|| loads[c[0] as usize..c[0] as usize + 2].to_vec())).collect()
}

fn arriving(h: &[f32]) -> f32 {
    let (nt, nl, nq) = (h[0] as usize, h[1] as usize, h[2] as usize);
    let q0 = 5 + 2 * nt + nl;
    (0..nq).map(|k| h[q0 + k * QUEUE_STRIDE + 7]).sum::<f32>()
}

/// T-3160: the kinds of day that run the same trains hold one copy of them, each the one an account made alone would
/// have to the bit; a line that runs its own weekend keeps its weekdays' apart, its Saturday and Sunday shared.
#[test]
fn kinds_of_day_running_the_same_trains_hold_them_once() {
    use crate::track::net::Weekend;
    use crate::track::world::Op;
    let (mut w, l) = setup(10.0);
    let li = l as usize;
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    let mut one = b.clone();
    one.ensure(&w.net, &w.svc);
    b.set_riders_day(&riders(l, [100.0, 300.0, 200.0, 200.0, 50.0]), 1);
    b.set_riders_day(&riders(l, [50.0, 250.0, 150.0, 150.0, 40.0]), 2);
    b.ensure(&w.net, &w.svc);
    let trains = |b: &Boarding, d: usize, r: usize| b.accounts[d][li].as_ref().unwrap().runs[r].trains.clone();
    let alone = |b: &Boarding, w: &crate::track::world::TrackWorld, d: usize, r: usize| {
        let lr = b.riders[d][li].as_ref().unwrap();
        let masks = [0, 1].map(|k| line_masks(&w.net, &w.svc, li, k));
        simulate_line(&w.net, &w.svc, li, lr, &b.peak, &masks, Some(Boarding::kind_row(d)), w.svc.eras_of(li)).into_iter().nth(r).unwrap()
    };
    for r in 0..2 {
        assert!(Arc::ptr_eq(&trains(&b, 0, r), &trains(&b, 1, r)) && Arc::ptr_eq(&trains(&b, 0, r), &trains(&b, 2, r)), "run {r}");
        for d in 0..3 {
            assert!(alone(&b, &w, d, r).trains.same(&trains(&b, d, r)), "kind {d} run {r}");
        }
    }
    // counted once: three kinds of day hold the trains one does
    let bytes = |b: &Boarding| b.mem_bytes().into_iter().filter(|x| x.0 == "order, dep0" || x.0 == "deps, levels, stop_dep").map(|x| x.1).sum::<usize>();
    assert_eq!(bytes(&b), bytes(&one));
    assert_ne!(b.line_summary_day(&w.svc, li, 1), b.line_summary_day(&w.svc, li, 0), "each kind its own riders");
    // a weekend of its own: half the trains
    w.apply(Op::Weekend { id: l, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
    assert!(w.net.runs_own_weekend(li));
    b.ensure(&w.net, &w.svc);
    for r in 0..2 {
        assert!(!Arc::ptr_eq(&trains(&b, 0, r), &trains(&b, 1, r)), "run {r}");
        assert!(Arc::ptr_eq(&trains(&b, 1, r), &trains(&b, 2, r)), "run {r}");
        assert!(trains(&b, 1, r).deps.len() < trains(&b, 0, r).deps.len());
        for d in 0..3 {
            assert!(alone(&b, &w, d, r).trains.same(&trains(&b, d, r)), "own weekend: kind {d} run {r}");
        }
    }
    assert!(bytes(&b) > bytes(&one));
}

#[test]
fn a_holiday_hour_reads_the_sunday_account_on_its_line_only() {
    // T-872, T-262: Monday, game day 8, is a holiday for line `l` only, run as a Sunday
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    b.set_riders_day(&riders(l, [100.0, 300.0, 200.0, 200.0, 50.0]), 1);
    b.set_riders_day(&riders(l, [50.0, 250.0, 150.0, 150.0, 40.0]), 2);
    let (sat, sun, mon, tue) = (6.0 * DAY + 8.0 * 3600.0, 7.0 * DAY + 8.0 * 3600.0, 8.0 * DAY + 8.0 * 3600.0, 9.0 * DAY + 8.0 * 3600.0);
    let (h_sat, h_sun) = (b.hour(&w.net, &w.svc, sat), b.hour(&w.net, &w.svc, sun));
    let (h_mon, h_tue) = (b.hour(&w.net, &w.svc, mon), b.hour(&w.net, &w.svc, tue));
    assert!((arriving(&h_mon) / arriving(&h_sat) - 5.0).abs() < 0.01);
    assert!((arriving(&h_mon) / arriving(&h_sun) - 10.0).abs() < 0.01);
    b.set_holidays(&[l as f64, 2.0, 8.0, 2.0, 20.0, 2.0]);
    assert_eq!(b.kind_at(mon, l as usize), 2);
    assert_eq!(b.kind_at(mon, l as usize + 1), 0);
    assert_eq!(b.kind_at(tue, l as usize), 0);
    assert_eq!(arriving(&b.hour(&w.net, &w.svc, mon)), arriving(&h_sun));
    assert_eq!(arriving(&b.hour(&w.net, &w.svc, tue)), arriving(&h_tue));
    // the day's account is Sunday's: today at Monday's end equals Sunday's
    assert_eq!(b.today(&w.net, &w.svc, mon + 15.0 * 3600.0), b.today(&w.net, &w.svc, sun + 15.0 * 3600.0));
    b.set_holidays(&[]);
    assert_eq!(arriving(&b.hour(&w.net, &w.svc, mon)), arriving(&h_mon));
    // a one-day weekend: Saturday listed as a weekday reads the weekday's account; Friday and
    // Saturday: Friday as a Sunday, Saturday as a Saturday
    b.set_holidays(&[l as f64, 1.0, 6.0, 0.0]);
    assert_eq!(b.kind_at(sat, l as usize), 0);
    assert_eq!(arriving(&b.hour(&w.net, &w.svc, sat)), arriving(&h_tue));
    let fri = 5.0 * DAY + 8.0 * 3600.0;
    b.set_holidays(&[l as f64, 2.0, 5.0, 2.0, 7.0, 0.0]);
    assert_eq!((b.kind_at(fri, l as usize), b.kind_at(sat, l as usize), b.kind_at(sun, l as usize)), (2, 1, 0));
}

#[test]
fn an_away_day_reads_its_own_account_or_the_sundays() {
    // T-264: a superholiday's away day is kind 3; without its riders it reads Sunday's
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    b.set_riders_day(&riders(l, [50.0, 250.0, 150.0, 150.0, 40.0]), 2);
    let (sun, mon) = (7.0 * DAY + 8.0 * 3600.0, 8.0 * DAY + 8.0 * 3600.0);
    let h_sun = b.hour(&w.net, &w.svc, sun);
    b.set_holidays(&[l as f64, 1.0, 8.0, AWAY as f64]);
    assert_eq!(b.kind_at(mon, l as usize), 2);
    assert_eq!(arriving(&b.hour(&w.net, &w.svc, mon)), arriving(&h_sun));
    b.set_riders_day(&riders(l, [25.0, 300.0, 100.0, 100.0, 20.0]), AWAY);
    assert_eq!(b.kind_at(mon, l as usize), AWAY);
    assert!((arriving(&h_sun) / arriving(&b.hour(&w.net, &w.svc, mon)) - 2.0).abs() < 0.01);
    b.set_riders_day(&[], AWAY);
    assert_eq!(b.kind_at(mon, l as usize), 2);
}

#[test]
fn rush_days_read_their_own_account_or_a_weekdays_and_a_sundays() {
    // T-1373: a going-out day is kind 4 and reads the weekday's without its riders, a coming-back
    // day kind 5 and reads Sunday's
    let (_, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    b.set_riders_day(&riders(l, [50.0, 250.0, 150.0, 150.0, 40.0]), 2);
    let (tue, wed) = (9.0 * DAY + 8.0 * 3600.0, 10.0 * DAY + 8.0 * 3600.0);
    b.set_holidays(&[l as f64, 2.0, 9.0, 4.0, 10.0, BACK as f64]);
    assert_eq!((b.kind_at(tue, l as usize), b.kind_at(wed, l as usize)), (0, 2));
    b.set_riders_day(&riders(l, [600.0, 300.0, 500.0, 300.0, 50.0]), 4);
    b.set_riders_day(&riders(l, [100.0, 400.0, 300.0, 300.0, 60.0]), BACK);
    assert_eq!((b.kind_at(tue, l as usize), b.kind_at(wed, l as usize)), (4, BACK));
}

/// A circle 0-1-2-3-4-5-0, ten trains an hour at high demand, and 100 riders an hour on run 0 for each
/// `(from, to)`, who stay on past the first stop where `to` comes before `from`.
fn circle(trips: &[(usize, usize)]) -> (crate::track::world::TrackWorld, u32, Vec<f32>) {
    let (mut w, ns) = crate::track::tests::ring_fixture();
    let mut stops = ns.clone();
    stops.push(ns[0]);
    let l = headway_line(&mut w, &stops, [10.0, 5.0, 2.5]);
    let n = stops.len();
    let mut v = vec![1.0; PERIODS];
    v.extend([l as f32, n as f32, n as f32]);
    let past = trips.iter().filter(|(from, to)| to < from).count() as f32;
    v.extend(PERIOD_HOURS.iter().flat_map(|&(h0, h1)| [100.0 * (h1 - h0) as f32 * past, 0.0]));
    for (h0, h1) in PERIOD_HOURS {
        let x = 100.0 * (h1 - h0) as f32;
        let mut board = vec![0.0; 2 * n];
        let mut alight = vec![0.0; 2 * n];
        for &(from, to) in trips {
            board[from] += x;
            alight[to] += x;
        }
        v.extend(board);
        v.extend(alight);
    }
    (w, l, v)
}

/// T-798: on a circle 0-1-2-3-4-5-0, riders from 4 to 1 ride on through the first stop: the
/// train leaves it with them aboard. The account's own total books them as boarding there again;
/// the past 24 hours (the line panel's riders) count each of them once, where they first boarded.
#[test]
fn a_circle_carries_its_riders_round_through_the_first_stop() {
    let (w, l, v) = circle(&[(4, 1)]);
    let n = 7;
    let mut b = Boarding::default();
    b.set_riders(&v);
    b.ensure(&w.net, &w.svc);
    let acc = b.accounts[0][l as usize].as_ref().unwrap();
    let ra = &acc.runs[0];
    let i = ra.trains.deps.iter().position(|&d| d > 8.0 * 3600.0).unwrap();
    // ten an hour at 100 an hour: about ten aboard from 4 round to 1
    for k in [4, 5, 0] {
        assert!((ra.load[i * n + k] - 10.0).abs() < 1.5, "stop {k}: {}", ra.load[i * n + k]);
    }
    assert!(ra.load[i * n + 1] < 0.5 && ra.load[i * n + 2] < 0.5, "they leave at 1");
    assert_eq!(ra.load[i * n + 6], 0.0);
    assert!((0..ra.load.len()).all(|i| ra.queues.q_after(i) < 1e-3), "nobody is left at the first stop");
    assert!((ra.boarded - ra.alighted).abs() < 1e-6 * ra.boarded.max(1.0));
    // demand's riders board once at 4 and once more, staying aboard, at the first stop
    let day = 100.0 * 24.0;
    assert!((ra.boarded - 2.0 * day).abs() < 0.02 * day, "{}", ra.boarded);
    let v = b.past_day(&w.net, &w.svc, 2.0 * DAY + 12.0 * 3600.0);
    assert!((v[3] - day).abs() < 0.02 * day, "{} {day}", v[3]);
    let spans = v[7] as usize;
    let stops = &v[8 + 2 * spans..8 + 2 * spans + n];
    assert!((stops[4] - day).abs() < 0.02 * day && stops[0].abs() < 0.02 * day, "{stops:?}");

    // with riders from 0 to 5 too, a quarter of those aboard would ride a whole lap by the alighting shares: every
    // stretch still carries demand's load
    let (w, l, v) = circle(&[(4, 1), (0, 5)]);
    let mut b = Boarding::default();
    b.set_riders(&v);
    b.ensure(&w.net, &w.svc);
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    let i = ra.trains.deps.iter().position(|&d| d > 8.0 * 3600.0).unwrap();
    // 100 an hour each, ten trains an hour then
    for (k, want) in [20.0, 10.0, 10.0, 10.0, 20.0, 10.0].into_iter().enumerate() {
        let load = ra.load[i * n + k] as f64;
        assert!((load - want).abs() < 0.02 * want, "stop {k}: {load}, demand has {want}");
        let day: f64 = ra.load.chunks_exact(n).map(|train| train[k] as f64).sum();
        assert!((day - 240.0 * want).abs() < 0.02 * 240.0 * want, "stop {k}: {day} a day, demand has {}", 240.0 * want);
        assert!(ra.load.chunks_exact(n).all(|train| train[k] > 0.0), "a train leaves stop {k} empty");
    }
    // the day's first train has those who ride on from its last ones: 200 an hour, 2.5 trains an hour at night
    let first = ra.trains.deps.iter().position(|&d| d >= START_HOUR * 3600.0).unwrap();
    let load = ra.load[first * n];
    assert!((load - 80.0).abs() < 8.0, "the first train after 3:00 leaves with {load}, demand has 80");
}

/// T-6855 (R95): on an open line whose run 0 carries on into run 1 and whose run 1 turns back,
/// riders boarding run 0 and alighting on run 1 stay aboard onto run 1's first stretch, nobody is
/// carried past the turn-back end, and the line's past-day riders count each once.
#[test]
fn t6855_an_open_line_carries_riders_through_a_carry_on_end_only() {
    let mut s = crate::track::wasm::test_util::scenes::teardrop_tail();
    crate::track::wasm::test_util::auto_off(&mut s.a);
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[s.first, s.mid, s.k], 6, 4, 2, 0, 0, "Tail".into()), 0, "{}", s.a.issue_text());
    let w = &s.a.w;
    let ls = &w.svc.lines[l as usize];
    assert_eq!(ls.carries_on, [true, false], "run 0 carries on, run 1 turns back");
    let n = ls.stops.len();
    assert_eq!(n, 3);
    assert_eq!([ls.runs[0].stop_s.len(), ls.runs[1].stop_s.len()], [n, n]);
    // 100/h boarding run 0 at 0 (first) and alighting on run 1 at 1 (mid); also 50/h boarding
    // run 1 at 1 (mid) with no alighting listed at run 1's last stop (first), which turns back
    // and must let everyone off rather than carrying into run 0.
    let mut v = vec![1.0; PERIODS];
    v.extend([l as f32, n as f32, n as f32]);
    v.extend(PERIOD_HOURS.iter().flat_map(|&(h0, h1)| [0.0, 100.0 * (h1 - h0) as f32]));
    for p in 0..PERIODS {
        let (h0, h1) = PERIOD_HOURS[p];
        let x = 100.0 * (h1 - h0) as f32;
        let y = 50.0 * (h1 - h0) as f32;
        let mut board = vec![0.0; 2 * n];
        let mut alight = vec![0.0; 2 * n];
        board[0] = x;
        alight[n + 1] = x;
        board[n + 1] = y;
        v.extend(board);
        v.extend(alight);
    }
    let mut b = Boarding::default();
    b.set_riders(&v);
    b.ensure(&w.net, &w.svc);
    let acc = b.accounts[0][l as usize].as_ref().unwrap();
    let (ra0, ra1) = (&acc.runs[0], &acc.runs[1]);
    let i0 = ra0.trains.deps.iter().position(|&d| d > 8.0 * 3600.0).unwrap();
    let i1 = ra1.trains.deps.iter().position(|&d| d > 8.0 * 3600.0).unwrap();
    let tph = w.net.line_tph[l as usize][0] as f32;
    let want0 = 100.0 / tph;
    let want1_end = 50.0 / tph;
    // run 0 carries its 100/h across both stretches and stays aboard into run 1's first stretch,
    // with nobody carried back into run 0 from run 1's turning end
    assert!((ra0.load[i0 * n] - want0).abs() < 0.2 * want0, "run 0 stop 0: {} (want {want0})", ra0.load[i0 * n]);
    assert!((ra0.load[i0 * n + 1] - want0).abs() < 0.2 * want0, "run 0 stop 1: {} (want {want0})", ra0.load[i0 * n + 1]);
    assert!((ra1.load[i1 * n] - want0).abs() < 0.2 * want0, "run 1 stop 0 (carried from run 0): {} (want {want0})", ra1.load[i1 * n]);
    assert!((ra1.load[i1 * n + 1] - want1_end).abs() < 0.2 * want1_end, "run 1 stop 1: {} (want {want1_end})", ra1.load[i1 * n + 1]);
    assert_eq!(ra0.load[i0 * n + 2], 0.0);
    assert_eq!(ra1.load[i1 * n + 2], 0.0);
    // run 0 boards 100/h; run 1 boards 100/h carried from run 0 plus 50/h of its own
    let day_x = 100.0 * 24.0;
    let day_y = 50.0 * 24.0;
    assert!((ra0.boarded - day_x).abs() < 0.02 * day_x, "ra0.boarded {} (no carry from run 1)", ra0.boarded);
    assert!((ra1.boarded - (day_x + day_y)).abs() < 0.02 * (day_x + day_y), "ra1.boarded {}", ra1.boarded);
    // past_day counts each rider once
    let pd = b.past_day(&w.net, &w.svc, 2.0 * DAY + 12.0 * 3600.0);
    assert!((pd[3] - (day_x + day_y)).abs() < 0.02 * (day_x + day_y), "past_day {} vs {}", pd[3], day_x + day_y);
    // the panel's shares: everyone off where run 1 turns back, not where run 0's riders stay on
    let midnight = 6.0 * DAY - ls.shift; // Friday into Saturday
    let half = PERIODS * 2 * n;
    let friday = b.line_alight(&w.net, &w.svc, l as usize, 0, midnight - 3600.0);
    assert_eq!(friday.len(), 2 * half);
    assert!(friday[half + n - 1] < 1.0, "{}", friday[half + n - 1]);
    assert_eq!(friday[half + 2 * n - 1], 1.0);
    let mut saturdays = v.clone();
    saturdays[PERIODS + 3..].iter_mut().for_each(|x| *x *= 2.0);
    b.set_riders_day(&saturdays, 1);
    assert_eq!(b.line_alight(&w.net, &w.svc, l as usize, 0, midnight)[0], 2.0 * friday[0]);
    assert_eq!(s.a.set_line_daily_mode(l, true), 0);
    assert_eq!(s.a.set_stop_time(l, 0, 2, 240), 0);
    assert_eq!(s.a.line_closing_stands(l), [240.0, 180.0]);
    let w = &s.a.w;
    b.ensure(&w.net, &w.svc);
    let acc = b.accounts[0][l as usize].as_ref().unwrap();
    assert!(acc.runs[1].load.chunks_exact(n).any(|train| train[0] > 0.0));
}

#[test]
fn a_line_with_room_carries_demands_load_and_leaves_no_one() {
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b.ensure(&w.net, &w.svc);
    let acc = b.accounts[0][l as usize].as_ref().unwrap();
    for ra in acc.runs.iter() {
        // every rider in the day boards and gets off
        assert!((ra.arrived - ra.boarded).abs() < 1e-6 * ra.arrived.max(1.0), "{} {}", ra.arrived, ra.boarded);
        assert!((ra.boarded - ra.alighted).abs() < 1e-6 * ra.boarded.max(1.0));
        assert!((0..ra.load.len()).all(|i| ra.queues.q_after(i) < 1e-3));
        // the day's arrivals are demand's
        assert!((ra.arrived - (500.0 * 8.0 + 200.0 * 10.0 + 50.0 * 6.0)).abs() < 1e-6);
    }
    // a morning-peak train carries a headway's riders: 500 an hour, 10 trains an hour
    let ra = &acc.runs[0];
    let i = ra.find(8.0 * 3600.0 + 60.0).or_else(|| ra.trains.deps.iter().position(|&d| d > 8.0 * 3600.0)).unwrap();
    assert!((ra.load[i * 3] - 50.0).abs() < 1.0, "{}", ra.load[i * 3]);
    assert_eq!(ra.load[i * 3 + 1], ra.load[i * 3]);
    assert_eq!(ra.load[i * 3 + 2], 0.0);
}

#[test]
fn today_counts_up_to_the_days_riders() {
    // T-293: boardings since midnight grow through the day to the day's riders
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b.ensure(&w.net, &w.svc);
    let day = 500.0 * 8.0 + 200.0 * 10.0 + 50.0 * 6.0;
    let at = |h: f64| {
        let v = b.today(&w.net, &w.svc, 2.0 * DAY + h * 3600.0);
        assert_eq!(v[0], 1.0);
        assert_eq!(v[1], l as f64);
        v[3]
    };
    let (night, noon, end) = (at(0.0), at(12.0), at(23.999));
    // at midnight: at most the trains leaving at 00:00 (the night's 50 an hour at each end)
    assert!(night < 150.0, "{night}");
    assert!(noon > 0.3 * 2.0 * day && noon < 0.7 * 2.0 * day, "{noon}");
    // both directions, everyone who arrived by the last train has boarded
    assert!((end - 2.0 * day).abs() < 0.02 * day, "{end} {}", 2.0 * day);
    // stops: A and C board, B nobody
    let v = b.today(&w.net, &w.svc, 2.0 * DAY + 23.999 * 3600.0);
    let spans = v[7] as usize;
    let stops = &v[8 + 2 * spans..8 + 2 * spans + 3];
    assert!(stops[1] < 1e-6 && (stops[0] - day).abs() < 0.02 * day, "{stops:?}");
}

#[test]
fn past_day_holds_a_whole_day_at_any_hour() {
    // T-446: the past 24 hours on weekdays are a whole weekday's riders, whatever the hour
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b.ensure(&w.net, &w.svc);
    let day = 2.0 * (500.0 * 8.0 + 200.0 * 10.0 + 50.0 * 6.0);
    for h in [0.0, 0.5, 7.25, 12.0, 18.9, 23.999] {
        let v = b.past_day(&w.net, &w.svc, 2.0 * DAY + h * 3600.0);
        assert_eq!(v[0], 1.0);
        assert!((v[3] - day).abs() < 0.02 * day, "{h}: {} {day}", v[3]);
    }
}

/// T-4149: `past_day` with lines' blocks kept from earlier reads gives what a read with nothing kept gives, as time
/// moves, the service changes ahead of its account, the account is worked out again and the riders change.
#[test]
fn past_day_kept_blocks_equal_a_fresh_read() {
    fn fresh(b: &Boarding, net: &Network, svc: &Service, t: f64) -> Vec<f64> {
        let c = b.clone();
        *c.day_memo.borrow_mut() = Default::default();
        c.past_day(net, svc, t)
    }
    fn same(b: &Boarding, net: &Network, svc: &Service, t: f64, what: &str) {
        let (got, want) = (b.past_day(net, svc, t), fresh(b, net, svc, t));
        assert_eq!(b.past_day_whole(net, svc, t).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{what}, whole");
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{what}");
    }
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b.ensure(&w.net, &w.svc);
    let t = 2.0 * DAY + 9.5 * 3600.0;
    same(&b, &w.net, &w.svc, t, "first read");
    same(&b, &w.net, &w.svc, t, "read again");
    same(&b, &w.net, &w.svc, t + 600.0, "ten minutes on");
    set_headway(&mut w, l, [20.0, 10.0, 5.0]);
    same(&b, &w.net, &w.svc, t + 600.0, "the service changed, its account not yet");
    b.ensure(&w.net, &w.svc);
    same(&b, &w.net, &w.svc, t + 600.0, "the account worked out again");
    b.set_riders(&riders(l, [900.0, 300.0, 700.0, 300.0, 80.0]));
    b.ensure(&w.net, &w.svc);
    same(&b, &w.net, &w.svc, t + 600.0, "new riders");
    b.clear();
    same(&b, &w.net, &w.svc, t + 600.0, "cleared");
}

/// T-4149: `line_periods` read again, kept, gives what a whole read gives as the service and the riders change.
#[test]
fn line_periods_kept_equal_a_whole_read() {
    fn same(b: &Boarding, svc: &Service, l: u32, what: &str) {
        for day in 0..DAY_KINDS {
            let (got, want) = (b.line_periods(svc, l as usize, day), b.line_periods_whole(svc, l as usize, day));
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{what}, day {day}");
        }
    }
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b.ensure(&w.net, &w.svc);
    same(&b, &w.svc, l, "first read");
    same(&b, &w.svc, l, "read again");
    set_headway(&mut w, l, [20.0, 10.0, 5.0]);
    b.ensure(&w.net, &w.svc);
    same(&b, &w.svc, l, "the account worked out again");
    b.set_riders(&riders(l, [900.0, 300.0, 700.0, 300.0, 80.0]));
    b.ensure(&w.net, &w.svc);
    same(&b, &w.svc, l, "new riders");
}

/// T-4240: new riders leave every account out of date, but an edit's steps (`ensure_service_some`) work out only the
/// lines whose service changed; the others keep their accounts until `ensure_some` reaches them, and `hour_kept` reads
/// them as they are.
#[test]
fn an_edits_steps_leave_new_riders_to_the_steps_after_them() {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b.ensure(&w.net, &w.svc);
    let t = 2.0 * DAY + 8.0 * 3600.0;
    let before = b.hour(&w.net, &w.svc, t);
    let id = b.accounts[0][l as usize].as_ref().unwrap().id;
    b.set_riders(&riders(l, [900.0, 300.0, 700.0, 300.0, 80.0]));
    let fresh = b.clone().hour(&w.net, &w.svc, t);
    assert_ne!(bits(&fresh), bits(&before), "the new riders load the trains otherwise");
    assert!(b.ensure_some(&w.net, &w.svc, 0), "out of date for the new riders");
    assert!(!b.ensure_service_some(&w.net, &w.svc, 0), "but not for an edit");
    assert_eq!(bits(&b.hour_kept(&w.net, &w.svc, t)), bits(&before), "the last riders' loads");
    assert_eq!(b.accounts[0][l as usize].as_ref().unwrap().id, id);
    set_headway(&mut w, l, [20.0, 10.0, 5.0]);
    assert!(b.ensure_service_some(&w.net, &w.svc, 0), "the service changed");
    assert!(!b.ensure_service_some(&w.net, &w.svc, usize::MAX));
    assert!(!b.ensure_some(&w.net, &w.svc, 0), "worked out with the new riders");
    let kept = b.hour_kept(&w.net, &w.svc, t);
    assert_eq!(bits(&kept), bits(&b.hour(&w.net, &w.svc, t)));
}

/// T-3550: an hour's loads wait only for the kind of day it reads: the edit's other kinds of day keep their accounts
/// until the steps after reach them, and the hour is the one every account made again would give.
#[test]
fn an_hours_loads_wait_only_for_its_kind_of_day() {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]), 0);
    b.set_riders_day(&riders(l, [300.0, 100.0, 300.0, 100.0, 30.0]), 1);
    b.ensure(&w.net, &w.svc);
    let t = 2.0 * DAY + 8.0 * 3600.0;
    let (today, other) = (b.kind_at(t, l as usize), 1 - b.kind_at(t, l as usize).min(1));
    let kept_id = b.accounts[other][l as usize].as_ref().unwrap().id;
    set_headway(&mut w, l, [20.0, 10.0, 5.0]);
    assert!(b.ensure_hours_some(&w.net, &w.svc, 0, &[t]), "the hour's kind of day owes its account");
    assert!(!b.ensure_hours_some(&w.net, &w.svc, usize::MAX, &[t]));
    assert_eq!(b.accounts[other][l as usize].as_ref().unwrap().id, kept_id, "the other kind of day waits");
    assert!(b.ensure_service_some(&w.net, &w.svc, 0), "and is still owed");
    let kept = b.hour_kept(&w.net, &w.svc, t);
    assert_eq!(b.accounts[other][l as usize].as_ref().unwrap().id, kept_id, "the hour made it no more than the steps");
    assert_eq!(bits(&kept), bits(&b.clone().hour(&w.net, &w.svc, t)), "the hour every account made again gives");
    assert_ne!(today, other);

    // the hour at Saturday's midnight waits for Saturday's account alone: Friday's trains have no loads until theirs is made
    b.ensure(&w.net, &w.svc);
    let sat = 6.0 * DAY;
    let friday_id = |b: &Boarding| b.accounts[0][l as usize].as_ref().unwrap().id;
    let was = friday_id(&b);
    set_headway(&mut w, l, [40.0, 20.0, 10.0]);
    assert!(!b.ensure_hours_some(&w.net, &w.svc, usize::MAX, &[sat]));
    let trips = w.svc.trips(&w.net, sat, sat + 3600.0);
    assert!(trips.iter().any(|t| t.day == 5), "a train from Friday still runs");
    let waiting = b.hour_kept(&w.net, &w.svc, sat);
    assert_eq!(friday_id(&b), was, "no second account is made for the hour");
    for (t, load) in trips.iter().zip(trip_loads_of(&waiting)) {
        assert_eq!(load.is_some(), t.day == 6, "{t:?}");
    }
    b.ensure(&w.net, &w.svc);
    assert!(trip_loads_of(&b.hour_kept(&w.net, &w.svc, sat)).iter().all(|load| load.is_some()));
}

/// T-4260: a line paused or broken loses its account in an edit's steps; undoing that (or unpausing) must make it again
/// at once, not leave it empty until new riders' steps reach it.
#[test]
fn an_undone_edit_gets_its_account_back_at_once() {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b.ensure(&w.net, &w.svc);
    let t = 2.0 * DAY + 8.0 * 3600.0;
    let before = b.hour(&w.net, &w.svc, t);
    w.svc.lines.make_mut(l as usize).running = false;
    assert!(!b.ensure_service_some(&w.net, &w.svc, usize::MAX));
    assert!(b.accounts[0][l as usize].is_none(), "a paused line has no account");
    w.svc.lines.make_mut(l as usize).running = true;
    assert!(b.ensure_service_some(&w.net, &w.svc, 0), "the line is back and owes its account");
    assert!(!b.ensure_service_some(&w.net, &w.svc, usize::MAX));
    assert_eq!(bits(&b.hour_kept(&w.net, &w.svc, t)), bits(&before), "its loads, not empty ones");
}

#[test]
fn period_totals_match_demand_with_the_busiest_hour_shapes() {
    let (w, l) = setup(12.0);
    let mut b = Boarding::default();
    let per_hour = [900.0, 400.0, 1000.0, 300.0, 40.0];
    let mut packed = riders(l, per_hour);
    packed[..PERIODS].copy_from_slice(&[1.4, 1.15, 1.4, 1.3, 1.5]);
    b.set_riders(&packed);
    b.ensure(&w.net, &w.svc);
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    let mut by_period = [0.0f64; PERIODS];
    for (i, &d) in ra.trains.deps.iter().enumerate() {
        by_period[period_at(d)] += ra.load[i * 3] as f64;
    }
    for p in 0..PERIODS {
        let (h0, h1) = PERIOD_HOURS[p];
        let want = per_hour[p] as f64 * (h1 - h0);
        // riders arriving in the last headway of a period board the next period's first train
        let hw_riders = per_hour[p].max(per_hour[(p + PERIODS - 1) % PERIODS]) as f64 * 3600.0 / (12.0 / 4.0) / 3600.0;
        assert!((by_period[p] - want).abs() <= hw_riders, "period {p}: {} against {want}", by_period[p]);
    }
    // and the morning peak's busiest train carries about 1.4 times the mean train
    let mean = per_hour[0] as f64 / 12.0;
    let peak = ra.trains.deps.iter().enumerate().filter(|(_, &d)| d >= 6.0 * 3600.0 && d < 10.0 * 3600.0).map(|(i, _)| ra.load[i * 3] as f64).fold(0.0, f64::max);
    assert!(peak > 1.45 * mean && peak < 1.85 * mean, "{peak} against a mean of {mean}");
}

/// docs/track-and-service.md "Trains and lines": two sections and two ordinary cars.
fn t7595_a_tram_section_boards_180() {
    use crate::track::params::TrackKind;
    use crate::track::tests::{edit_line, line_data, piece_data};
    use crate::track::tracks::Tracks;
    use crate::track::wasm::test_util::lay_piece;

    // `room`: what the line's two cars take
    let check = |kind, room: f64, left| {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        let e = w.net.alloc_edge();
        let mut piece = piece_data(a, b, &[], Tracks::new(2), true);
        piece.kind = kind;
        w.apply(lay_piece(&w.net, e, piece)).unwrap();
        station(&mut w, a, 80);
        station(&mut w, b, 80);
        let id = w.net.alloc_line();
        let mut data = line_data(&w, &[a, b], id, Some([2; 3]));
        data.cars = 2;
        edit_line(&mut w, id, data).unwrap();
        let l = id as usize;
        let ls = &w.svc.lines[l];
        assert_eq!((ls.cars, ls.crush(), ls.rated()), (2, room, room * 2.0 / 3.0));

        // A single group arrives together, so the next departure sees exactly 400 waiting.
        let empty = vec![0.0; 4 * PERIODS];
        let lr = LineRiders { n: [2, 2], board: empty.clone(), alight: empty, come: vec![], aboard: Default::default() };
        let run = simulate_with(&w.net, &w.svc, l, 0, &lr, &[1.0; PERIODS], false, true, false,
            None, None, &[], Some(&[(DAY + 8.0 * 3600.0, 400.0)]), &mut vec![]);
        let i = run.load.iter().position(|&load| load > 0.0).unwrap();
        assert_eq!((run.load[i], run.queues.q_after(i)), (400.0 - left, left));
    };
    check(TrackKind::Tram, 360.0, 40.0);
    check(TrackKind::Regular, 450.0, 0.0);
}

#[test]
fn an_overloaded_line_leaves_people_behind_and_the_queue_clears() {
    t7595_a_tram_section_boards_180();
    // 10 trains an hour of crush 2,250 (10 cars) = 22,500 an hour; 30,000 an hour arrive in
    // the morning peak
    let (w, l) = setup(10.0);
    let cap = w.svc.lines[l as usize].crush();
    assert_eq!(cap, 2250.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [20000.0 * X, 2000.0 * X, 2000.0 * X, 2000.0 * X, 100.0 * X]));
    b.ensure(&w.net, &w.svc);
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    let m = ra.trains.deps.len();
    // the queue at A, train by train through the day
    let q: Vec<(f64, f32, f32)> = (0..m).map(|j| (ra.stop_times(0).at(j), ra.queues.q_after(ra.trains.order.get(j) * 3), ra.load[ra.trains.order.get(j) * 3])).collect();
    let at = |h: f64| q.iter().filter(|e| e.0 < h * 3600.0).next_back().unwrap().1;
    assert!(at(7.0) > 0.0 && at(9.0) >= at(7.0), "{} {}", at(7.0), at(9.0));
    // T-1067: 750 more a train than it takes, until the platform holds WAITING_CAP as a train
    // comes (3,000 arriving a headway): 2,750 left as each leaves, from about 07:00 to 10:00
    assert!(q.iter().filter(|e| e.0 > 7.2 * 3600.0 && e.0 < 10.0 * 3600.0).all(|e| (e.1 as f64 - (WAITING_CAP - cap)).abs() < 1e-3), "{}", at(9.0));
    // every train in the peak leaves full
    assert!(q.iter().filter(|e| e.0 > 6.5 * 3600.0 && e.0 < 10.0 * 3600.0).all(|e| (e.2 as f64 - cap).abs() < 1e-3));
    // midday trains (10 an hour, 22,500 of room against 3,000 arriving) clear it within the hour
    assert!(at(10.0) > 0.0 && at(11.0) < 1.0, "{} {}", at(10.0), at(11.0));
    // nobody is lost: in = on + turned away (the day ends with nobody waiting): the peak's
    // 30,000 too many less the 2,750 still waiting at its end, who board at midday
    assert!((ra.gave_up - (30000.0 - (WAITING_CAP - cap))).abs() < 1000.0, "{}", ra.gave_up);
    assert!((ra.arrived - ra.boarded - ra.gave_up).abs() < 1e-6 * ra.arrived);
    // riders left behind and long waits are reported for the peak's hours
    assert!(ra.left_h[8] > 1000.0);
    assert!(ra.wait_h[9] > 600.0, "{}", ra.wait_h[9]);
    // once it has cleared, the longest wait is a headway (10 trains an hour at midday)
    assert!(ra.wait_h[15] < 730.0, "{}", ra.wait_h[15]);
    // the day's boardings in `today` leave out those turned away
    let v = b.today(&w.net, &w.svc, 2.0 * DAY + 23.999 * 3600.0);
    let boarded: f64 = b.accounts[0][l as usize].as_ref().unwrap().runs.iter().map(|r| r.boarded).sum();
    assert!((v[3] - boarded).abs() < 0.01 * boarded, "{} {boarded}", v[3]);
}

/// T-1067, T-1255: riders whom full trains leave behind for GIVE_UP_S go another way, as do those
/// who find the platform holding as many as the trains of the next WAIT_FOR_ROOM_S take (at most
/// WAITING_CAP), so nobody waits past GIVE_UP_S.
#[test]
fn riders_left_behind_too_long_go_another_way() {
    // 2 trains an hour of 2,400 against 6,000 an hour from 06:00 to 16:00
    let (w, l) = setup(2.0);
    let cap = w.svc.lines[l as usize].crush();
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [4000.0 * X, 4000.0 * X, 500.0 * X, 500.0 * X, 50.0 * X]));
    b.ensure(&w.net, &w.svc);
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    let m = ra.trains.deps.len();
    // the queue grows 600 a train through the morning and fills the platform before noon
    let most = (0..m).map(|j| ra.queues.q_after(j * 3)).fold(0.0f32, f32::max) as f64;
    assert!(most <= WAITING_CAP - cap + 1e-3, "{most}");
    let gave_by_noon: f64 = (0..m).filter(|&j| ra.stop_times(0).at(j) < 12.5 * 3600.0).map(|j| ra.queues.gone(ra.trains.order.get(j) * 3) as f64).sum();
    let gave_after: f64 = (0..m).filter(|&j| ra.stop_times(0).at(j) > 12.5 * 3600.0).map(|j| ra.queues.gone(ra.trains.order.get(j) * 3) as f64).sum();
    assert!(gave_by_noon > 0.0 && gave_after > 0.0, "{gave_by_noon} {gave_after}");
    // whoever is left waits at most GIVE_UP_S past their first train (T-1255: on a train every 30
    // minutes or rarer, a rider joins only for a train with room)
    let longest = ra.wait_h[6..16].iter().fold(0.0f32, |a, &b| a.max(b)) as f64;
    assert!(longest > 1800.0 && longest <= GIVE_UP_S + 1.0, "{longest}");
    assert!(ra.gave_up > 1000.0, "{}", ra.gave_up);
    assert!((ra.arrived - ra.boarded - ra.gave_up).abs() < 1e-6 * ra.arrived);
    let gone: f64 = (0..ra.load.len()).map(|i| ra.queues.gone(i) as f64).sum();
    assert!((gone - ra.gave_up).abs() < 1e-3 * ra.gave_up);
}

/// T-1255: riders come to the platform (`set_arrivals_day`, here three times the boardings) and
/// wait only while the riders ahead get on within WAIT_FOR_ROOM_S; the rest go another way and count
/// that wait in the line's crowding.
#[test]
fn riders_come_and_wait_only_for_a_train_with_room_soon() {
    // 10 trains an hour of 2,400: 24,000 an hour against 12,000 boarding and 36,000 coming
    let (w, l) = setup(10.0);
    let cap = w.svc.lines[l as usize].crush();
    let mut b = Boarding::default();
    let per_hour = [8000.0 * X, 1000.0 * X, 1000.0 * X, 1000.0 * X, 50.0 * X];
    b.set_riders(&riders(l, per_hour));
    b.ensure(&w.net, &w.svc);
    let calm = b.line_periods(&w.svc, l as usize, 0);
    let mut come = vec![l as f32, 3.0, 3.0];
    for p in 0..PERIODS {
        let (h0, h1) = PERIOD_HOURS[p];
        let x = per_hour[p] * (h1 - h0) as f32 * if p == 0 { 3.0 } else { 1.0 };
        come.extend([x, 0.0, 0.0, x, 0.0, 0.0]);
    }
    b.set_arrivals_day(&come, 0);
    b.ensure(&w.net, &w.svc);
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    let m = ra.trains.deps.len();
    // every peak train leaves full and the platform holds at most the next 30 minutes' trains
    let peak: Vec<usize> = (0..m).filter(|&j| ra.stop_times(0).at(j) > 7.0 * 3600.0 && ra.stop_times(0).at(j) < 9.5 * 3600.0).map(|j| ra.trains.order.get(j)).collect();
    assert!(peak.iter().all(|&i| (ra.load[i * 3] as f64 - cap).abs() < 1e-3));
    let most = (0..m).map(|i| ra.queues.q_after(i * 3)).fold(0.0f32, f32::max) as f64;
    assert!(most <= 5.0 * cap + 1e-3, "{most}");
    // so nobody waits much beyond 30 minutes for a train with room (the head of the queue: a
    // headway more)
    let longest = ra.wait_h[6..11].iter().fold(0.0f32, |a, &b| a.max(b)) as f64;
    // (the platform's WAITING_CAP holds about two trains' riders: two headways and more)
    assert!(longest > 600.0 && longest <= WAIT_FOR_ROOM_S + 2.0 * 360.0 + 1.0, "{longest}");
    assert!(ra.gave_up > 10000.0 && (ra.arrived - ra.boarded - ra.gave_up).abs() < 1e-6 * ra.arrived, "{}", ra.gave_up);
    // the riders turned away count the wait in the period's crowding, and are counted
    let v = b.line_periods(&w.svc, l as usize, 0);
    let p = |v: &[f64], p: usize, i: usize| v[p * PERIOD_STRIDE + i];
    assert!(p(&v, 0, 8) > 10000.0 && p(&calm, 0, 8) == 0.0, "{} {}", p(&v, 0, 8), p(&calm, 0, 8));
    assert!(p(&v, 0, 4) / p(&v, 0, 2) > 10.0 * 60.0 && p(&calm, 0, 4) / p(&calm, 0, 2) < 60.0, "{} {}", p(&v, 0, 4) / p(&v, 0, 2), p(&calm, 0, 4) / p(&calm, 0, 2));
}

#[test]
fn the_line_summary_names_the_full_trains_and_when() {
    // T-230: 30,000 an hour against 24,000 in the morning peak only
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [20000.0 * X, 2000.0 * X, 2000.0 * X, 2000.0 * X, 100.0 * X]));
    b.ensure(&w.net, &w.svc);
    let s = b.line_summary(&w.svc, l as usize);
    assert!((s[0] - 1.0).abs() < 1e-6, "fullest {}", s[0]);
    assert!(s[1] >= 60.0, "{} full trains", s[1]); // 10 an hour each way through the peak
    assert!(s[2] > 10000.0 && s[3] > 1200.0, "{s:?}");
    // one span: from the peak's start until the next trains have cleared the queue (by 10:30)
    let spans: Vec<(f64, f64)> = (0..s[4] as usize).map(|k| (s[5 + 2 * k], s[6 + 2 * k])).collect();
    assert_eq!(spans.len(), 1, "{spans:?}");
    assert!(spans[0].0 >= 6.0 * 3600.0 && spans[0].0 < 7.0 * 3600.0 && spans[0].1 > 10.0 * 3600.0 && spans[0].1 < 10.5 * 3600.0, "{spans:?}");
    // a line with room: no full trains, nobody left
    let (w2, l2) = setup(10.0);
    let mut b2 = Boarding::default();
    b2.set_riders(&riders(l2, [500.0, 200.0, 500.0, 200.0, 50.0]));
    b2.ensure(&w2.net, &w2.svc);
    let s2 = b2.line_summary(&w2.svc, l2 as usize);
    assert!(s2[0] < 0.1 && s2[1] == 0.0 && s2[2] < 1e-3 && s2[4] == 0.0, "{s2:?}");
    // T-477, T-491: by period, the full trains, riders left behind and their wait fall in the
    // morning peak, spilling into midday while the queue clears; none at night
    let v = b.line_periods(&w.svc, l as usize, 0);
    let p = |p: usize, i: usize| v[p * PERIOD_STRIDE + i];
    assert!(p(0, 1) >= 60.0 && p(0, 3) > 10000.0, "{v:?}");
    assert!(p(4, 1) == 0.0 && p(4, 0) > 0.0 && p(4, 4) == 0.0, "{v:?}");
    // the average morning rider waits minutes for a train with room; everyone rides
    assert!(p(0, 4) / p(0, 2) > 300.0 && p(0, 5) > 0.0, "{v:?}");
    assert!(p(1, 4) > 0.0, "{v:?}");
    let v2 = b2.line_periods(&w2.svc, l2 as usize, 0);
    assert!(v2[..PERIODS * PERIOD_STRIDE].chunks(PERIOD_STRIDE).all(|c| c[1] == 0.0 && c[3] < 1e-3 && c[4] < 1e-3 && c[5] > 0.0), "{v2:?}");
    // T-818: every rider rides some km, so the km-weighted sums are positive and no larger than
    // the plain ones times the line's length; the stops' waits add up to the period's
    let len_km = (w.svc.lines[l as usize].runs[0].stop_s.last().unwrap() - w.svc.lines[l as usize].runs[0].stop_s[0]) / 1000.0;
    assert!(p(0, 6) > 0.0 && p(0, 6) <= p(0, 4) * len_km + 1e-6 && p(0, 7) > 0.0 && p(0, 7) <= p(0, 2) * len_km + 1e-6, "{v:?}");
    let n = w.svc.lines[l as usize].stops.len();
    let at: f64 = v[PERIODS * PERIOD_STRIDE..PERIODS * PERIOD_STRIDE + n].iter().sum();
    assert!(v.len() == PERIODS * (PERIOD_STRIDE + 2 * n + 3 * (n - 1)) + 24 && (at - p(0, 4)).abs() < 1e-6 * p(0, 4).max(1.0), "{at} {}", p(0, 4));
    // T-1926: the stretches' waits and arrivals follow, and the morning's average wait there is minutes
    let sh = PERIODS * (PERIOD_STRIDE + 2 * n);
    let (here, came): (f64, f64) = (v[sh..sh + n - 1].iter().sum(), v[sh + PERIODS * (n - 1)..sh + PERIODS * (n - 1) + n - 1].iter().sum());
    assert!(came > 0.0 && here / came > 300.0, "{here} {came}");
    // T-2236: then each period's busiest hour's load on each stretch: the morning's trains packed
    // to crush somewhere, 150% of the rated load
    let pk = &v[sh + 2 * PERIODS * (n - 1)..];
    let morning = pk[..n - 1].iter().fold(0.0f64, |a, &b| a.max(b));
    assert!((morning - CRUSH_PER_CAR / RATED_PER_CAR).abs() < 0.01 && pk.iter().all(|&x| (0.0..=1.501).contains(&x)), "{pk:?}");
    // T-2337: the load by hour ends it: the busiest hour is in the morning's, none past it
    let by_hour = &v[v.len() - 24..];
    assert!(by_hour[6..10].iter().any(|&x| (x - morning).abs() < 1e-9) && by_hour.iter().all(|&x| x <= morning + 1e-9), "{by_hour:?}");
    // T-472: at 08:00 the trains in service are about the line's peak trains, every one full
    let v = b.past_day(&w.net, &w.svc, 2.0 * DAY + 8.0 * 3600.0);
    // T-491: the period now's wait, arrivals and ride end the block, then T-818's two (T-1255: the
    // wait and arrivals at the platforms where trains come full, here every one)
    let (wait, arrived) = (v[v.len() - 5], v[v.len() - 4]);
    assert!((wait - p(0, 9)).abs() < 1e-6 && (arrived - p(0, 10)).abs() < 1e-6 && wait > 0.0);
    // T-2236: the morning's load past rated ends it
    assert!((v[v.len() - 1] - morning).abs() < 1e-9, "{}", v[v.len() - 1]);
    let (on, packed, trains) = (v[v.len() - 8], v[v.len() - 7], v[v.len() - 6]);
    assert!(on > 0.0 && (on - w.svc.lines[l as usize].trains[HIGH] as f64).abs() <= 2.0 && packed == on, "{on} {packed}");
    // T-481: the full trains are counted out of every trip in the 24 hours
    assert!(trains >= v[4] && trains > 100.0, "{trains} trips, {} full", v[4]);
}

#[test]
fn a_queue_that_lasts_the_night_carries_round_the_day() {
    // the night (2.5 trains an hour, 6,000 of room) gets 9,000 an hour: still waiting at 03:00
    let (w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [2000.0 * X, 2000.0 * X, 2000.0 * X, 2000.0 * X, 6000.0 * X]));
    b.ensure(&w.net, &w.svc);
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    let quick = simulate(&w.net, &w.svc, l as usize, 0, b.riders[0][l as usize].as_ref().unwrap(), &b.peak, false);
    assert!(quick.leftover > 1000.0, "{}", quick.leftover);
    // the kept account is the warm one: the first train after 03:00 already finds a queue
    let i = ra.trains.deps.iter().position(|&d| d >= START_HOUR * 3600.0).unwrap();
    assert!(ra.queues.q_after(i * 3) > 1000.0, "{}", ra.queues.q_after(i * 3));
    let j = quick.trains.deps.iter().position(|&d| d >= START_HOUR * 3600.0).unwrap();
    // (T-1255: a train's worth more, the platform holding only the next 30 minutes' trains)
    assert!(ra.queues.q_after(i * 3) > quick.queues.q_after(j * 3) + 500.0, "{} {}", ra.queues.q_after(i * 3), quick.queues.q_after(j * 3));
    // and every departure of the day is in it once, in time order
    assert_eq!(ra.trains.deps.len(), quick.trains.deps.len());
    assert!(ra.trains.deps.windows(2).all(|p| p[0] < p[1]));
}

#[test]
fn a_change_mid_peak_keeps_the_account_on_the_drawn_trains() {
    // T-206: 10 an hour cut to 4 at 08:20; trains already running keep their loads, and
    // every train drawn around the change has its own account
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [3000.0, 2000.0, 2000.0, 2000.0, 100.0]));
    let now = 2.0 * DAY + 8.0 * 3600.0 + 1200.0;
    b.ensure(&w.net, &w.svc);
    let before_trips = w.svc.trips(&w.net, now - 600.0, now);
    let loads_before: Vec<Option<Vec<f32>>> = before_trips.iter().map(|t| b.trip_account(t.line, t.run as usize, t.dep, t.day)).collect();
    let before = w.svc.before_edit(&w.net, now, None);
    set_headway(&mut w, l, [4.0, 5.0, 2.5]);
    w.svc.note_changes(&w.net, &before, now);
    b.ensure(&w.net, &w.svc);
    for epoch in [now - 1200.0, now + 2400.0] {
        for t in w.svc.trips(&w.net, epoch, epoch + 3600.0) {
            assert!(b.trip_account(t.line, t.run as usize, t.dep, t.day).is_some(), "{t:?} has no account");
        }
    }
    // the trains that left before the change were already full or not: the same riders
    for (t, was) in before_trips.iter().zip(&loads_before) {
        if t.dep < now - 900.0 {
            assert_eq!(&b.trip_account(t.line, t.run as usize, t.dep, t.day), was, "{t:?}");
        }
    }
    // fewer trains: riders now wait, on the drawn departures
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    let late = ra.trains.deps.iter().enumerate().filter(|(_, &d)| d > (now + 600.0).rem_euclid(DAY) && d < (now + 3000.0).rem_euclid(DAY)).count();
    assert!(late <= 5, "{late} departures in 40 minutes at 4 an hour");
}

/// T-309: a London line and a New York line in one Mercator world, on the registry's time
/// zones (New York's and Toronto's; London is in none, so its longitude's UTC+0). The same
/// schedule and riders run on each city's own hours.
#[test]
fn a_london_line_runs_on_londons_hours() {
    use crate::track::localtime::TimeZones;
    use crate::track::net::Network;
    use crate::track::world::TrackWorld;
    let mut net = Network::new(-73.985, 40.758, true);
    net.time_zones = TimeZones::from_table(&[-5.0, 120_000.0, -73.985, 40.758, -5.0, -79.3832, 43.6534, -5.0]);
    let mut w = TrackWorld::new(net);
    let city = |w: &mut TrackWorld, lon: f64, lat: f64| {
        let k = 1.0 / (lat * std::f64::consts::PI / 180.0).cos();
        let (x, y) = w.net.frame().from_lonlat(lon, lat);
        let (x, y) = (quant(x), quant(y));
        let s: Vec<u32> = (0..3).map(|i| node(w, x + i as f64 * 3000.0 * k, y, 0)).collect();
        edge(w, s[0], s[1], &[], 0).unwrap();
        edge(w, s[1], s[2], &[], 0).unwrap();
        for &n in &s {
            station(w, n, 200);
        }
        line(w, &s, [10.0, 5.0, 2.5])
    };
    let nyc = city(&mut w, -73.99, 40.75);
    let lon = city(&mut w, -0.12, 51.51);
    assert_eq!(w.svc.lines[nyc as usize].shift, 0.0);
    assert_eq!(w.svc.lines[lon as usize].shift, 5.0 * 3600.0);
    // service periods: the morning peak's ten an hour start at 06:00 local, 01:00 game time
    let day = 3.0 * DAY;
    let levels = |l: u32, h: f64| -> Vec<u8> {
        // the hour's last 10 minutes left out: the next period leaves half a run early (T-835)
        let mut v: Vec<u8> = w.svc.trips(&w.net, day + h * 3600.0, day + (h + 1.0) * 3600.0).iter().filter(|t| t.line == l && t.draw >= day + h * 3600.0 && t.draw < day + (h + 1.0) * 3600.0 - 600.0).map(|t| t.level).collect();
        v.dedup();
        v
    };
    assert_eq!(levels(lon, 0.0), vec![LOW as u8]);
    assert_eq!(levels(lon, 1.0), vec![HIGH as u8]);
    assert_eq!(levels(nyc, 1.0), vec![LOW as u8]);
    assert_eq!(levels(nyc, 6.0), vec![HIGH as u8]);
    // every window agrees on the departures, across the change of period too
    let deps = |a: f64, b: f64| {
        let mut v = vec![];
        w.svc.run_deps(&w.net, lon as usize, 1, day + a * 3600.0, day + b * 3600.0, &mut v);
        v.iter().map(|t| t.dep).collect::<Vec<f64>>()
    };
    let mut two = deps(0.5, 1.0);
    two.extend(deps(1.0, 1.7));
    assert_eq!(deps(0.5, 1.7), two);
    // the boarding account: London at 03:00 game time is its 08:00, New York's at 08:00
    let mut b = Boarding::default();
    let mut wk = riders(nyc, [500.0, 200.0, 500.0, 200.0, 50.0]);
    wk.extend_from_slice(&riders(lon, [500.0, 200.0, 500.0, 200.0, 50.0])[PERIODS..]);
    b.set_riders_day(&wk, 0);
    let mut we = riders(nyc, [100.0, 300.0, 200.0, 200.0, 10.0]);
    we.extend_from_slice(&riders(lon, [100.0, 300.0, 200.0, 200.0, 10.0])[PERIODS..]);
    b.set_riders_day(&we, 1);
    let arriving = |h: &[f32], l: u32| {
        let (nt, nl, nq) = (h[0] as usize, h[1] as usize, h[2] as usize);
        let q0 = 5 + 2 * nt + nl;
        (0..nq).map(|k| &h[q0 + k * QUEUE_STRIDE..q0 + (k + 1) * QUEUE_STRIDE]).filter(|q| q[1] as u32 == l).map(|q| q[7]).sum::<f32>()
    };
    let at = |b: &mut Boarding, h: f64| b.hour(&w.net, &w.svc, day + h * 3600.0);
    let (h3, h8) = (at(&mut b, 3.0), at(&mut b, 8.0));
    // 500 an hour at each end in the morning peak, 50 at night
    assert!((arriving(&h3, lon) - 1000.0).abs() < 1.0, "{}", arriving(&h3, lon));
    assert!((arriving(&h3, nyc) - 100.0).abs() < 1.0, "{}", arriving(&h3, nyc));
    assert!((arriving(&h8, nyc) - 1000.0).abs() < 1.0, "{}", arriving(&h8, nyc));
    // every London trip of the hour has its load in the account
    let trips = w.svc.trips(&w.net, day + 3.0 * 3600.0, day + 4.0 * 3600.0);
    assert!(trips.iter().filter(|t| t.line == lon).all(|t| b.trip_account(t.line, t.run as usize, t.dep, t.day).is_some()));
    // weekends by the local day: game day 6 (Saturday) starts five hours early in London,
    // at 19:00 on Friday game time (day 5), where New York is still on Friday evening
    let fri = 5.0 * DAY + 20.0 * 3600.0 - day;
    let h = at(&mut b, fri / 3600.0);
    assert!((arriving(&h, lon) - 20.0).abs() < 0.5, "{}", arriving(&h, lon)); // Saturday 01:00
    assert!((arriving(&h, nyc) - 400.0).abs() < 1.0, "{}", arriving(&h, nyc)); // Friday 20:00
    // fares follow: today's boardings count from London's midnight
    let v = b.today(&w.net, &w.svc, day + 3.0 * 3600.0);
    assert_eq!(v[0], 2.0);
}

/// T-309: the real New York save (artifacts/trainworld/saves/T-007-real-nyc.save, Anita's) runs exactly as
/// before local time with the registry's time zones: every line is on New York's time, and a
/// week of drawn trips, every hour's boarding slice, today's counts and the line summaries are
/// bit-identical to the network without a time zone table. Runs on request, on the save's
/// track bytes (gunzipped, after its JSON header): `T309_TRACK=<file> cargo test --manifest-path
/// sim/Cargo.toml --release t309 -- --ignored --nocapture`.
#[test]
#[ignore]
fn t309_real_save_runs_as_before() {
    use crate::track::localtime::TimeZones;
    use crate::track::world::TrackWorld;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let bytes = std::fs::read(std::env::var("T309_TRACK").expect("T309_TRACK: the save's track bytes")).unwrap();
    // the registry's table, as app/src/game/localTime.ts builds it
    let reg = std::fs::read_to_string(format!("{root}/app/src/game/registry.json")).unwrap();
    let num = |s: &str| s.trim().trim_end_matches(',').trim().parse::<f64>().unwrap();
    let clock = num(reg.split("\"clockUtcOffset\":").nth(1).unwrap().split('\n').next().unwrap());
    let mut table = vec![clock, 120_000.0];
    for city in reg.split("\"center\": [").skip(1) {
        let mut it = city.split(']').next().unwrap().split(',');
        let (lon, lat) = (num(it.next().unwrap()), num(it.next().unwrap()));
        let off = num(city.split("\"utcOffset\":").nth(1).unwrap().split('\n').next().unwrap());
        table.extend([lon, lat, off]);
    }
    println!("time zone table: {} zones, clock UTC{clock}", (table.len() - 2) / 3);
    let a = TrackWorld::new(crate::track::save::decode(&bytes).unwrap());
    let mut net = crate::track::save::decode(&bytes).unwrap();
    net.time_zones = TimeZones::from_table(&table);
    let b = TrackWorld::new(net);
    let running: Vec<usize> = (0..b.svc.lines.len()).filter(|&l| b.svc.lines[l].running).collect();
    assert!(running.iter().all(|&l| b.svc.lines[l].shift == 0.0));
    assert!(b.net.time_zones.set);
    println!("{} running lines, all on New York's time", running.len());
    let day = 2.0 * DAY;
    let mut trips = 0;
    for h in 0..(7 * 24) {
        let (t0, t1) = (day + h as f64 * 3600.0, day + (h + 1) as f64 * 3600.0);
        let (x, y) = (a.svc.trips(&a.net, t0, t1), b.svc.trips(&b.net, t0, t1));
        assert_eq!(x, y, "hour {h}");
        trips += x.len();
    }
    // made-up riders on every running line (the account's arithmetic is what is compared)
    let packed = |scale: f32| {
        let mut v = vec![1.4, 1.15, 1.4, 1.3, 1.5];
        for &l in &running {
            let n = b.svc.lines[l].stops.len();
            v.extend([l as f32, n as f32, n as f32]);
            v.extend([0.0; 2 * PERIODS]);
            for p in 0..PERIODS {
                let x = scale * (p as f32 + 1.0) * 37.0;
                v.extend((0..2 * n).map(|k| if k % n + 1 < n { x } else { 0.0 }));
                v.extend((0..2 * n).map(|k| if k % n > 0 { x } else { 0.0 }));
            }
        }
        v
    };
    let (mut ba, mut bb) = (Boarding::default(), Boarding::default());
    for bo in [&mut ba, &mut bb] {
        bo.set_riders_day(&packed(1.0), 0);
        bo.set_riders_day(&packed(0.6), 1);
    }
    for h in 0..(7 * 24) {
        let t = day + h as f64 * 3600.0;
        let (x, y) = (ba.hour(&a.net, &a.svc, t), bb.hour(&b.net, &b.svc, t));
        assert!(x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()), "hour {h}");
        let (x, y) = (ba.today(&a.net, &a.svc, t + 1234.5), bb.today(&b.net, &b.svc, t + 1234.5));
        assert!(x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()), "today {h}");
    }
    for &l in &running {
        for d in 0..DAY_KINDS {
            assert_eq!(ba.line_summary_day(&a.svc, l, d), bb.line_summary_day(&b.svc, l, d));
        }
    }
    println!("a week: {trips} trips, every hourly boarding slice and today's counts bit-identical");
}

/// T-554: riders changing from a train reach their next platform a transfer walk after it
/// leaves, the hour's arrivals stay the same, and the account itself does not move.
#[test]
fn riders_changing_lines_arrive_with_their_train() {
    // line 1 A - B - C every 6 minutes at the peak; line 2 E - F - G every 15, ending at G,
    // 60 m from B
    let (mut w, l1) = setup(10.0);
    let e = node(&mut w, 3000.0, 6060.0, 0);
    let f = node(&mut w, 3000.0, 3060.0, 0);
    let g = node(&mut w, 3000.0, 60.0, 0);
    edge(&mut w, e, f, &[], 0).unwrap();
    edge(&mut w, f, g, &[], 0).unwrap();
    for n in [e, f, g] {
        station(&mut w, n, 200);
    }
    let l2 = line(&mut w, &[e, f, g], [4.0, 2.0, 1.0]);
    let mut v = vec![1.0; PERIODS];
    let hours = |p: usize| (PERIOD_HOURS[p].1 - PERIOD_HOURS[p].0) as f32;
    v.extend([l1 as f32, 3.0, 3.0]);
    v.extend([0.0; 2 * PERIODS]);
    for p in 0..PERIODS {
        let (x, y) = (300.0 * hours(p), 200.0 * hours(p));
        v.extend([x, y, 0.0, x, y, 0.0, 0.0, 0.0, x + y, 0.0, 0.0, x + y]);
    }
    v.extend([l2 as f32, 3.0, 3.0]);
    v.extend([0.0; 2 * PERIODS]);
    for p in 0..PERIODS {
        let z = 200.0 * hours(p);
        v.extend([z, z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0 * z, 0.0, 0.0, 0.0]);
    }
    let day_b: f32 = (0..PERIODS).map(|p| 200.0 * hours(p)).sum();
    let mut b = Boarding::default();
    b.set_riders(&v);
    let epoch = 3.0 * DAY + 8.0 * 3600.0;
    let before = b.hour(&w.net, &w.svc, epoch);
    // half of B's boarders each way come off line 2 at G
    let middle = w.svc.lines[l1 as usize].stop_node(0, 1).unwrap();
    let pair = |from: u32, to: u32, run: f32| [l2 as f32, 0.0, 2.0, from as f32, l1 as f32, run, 1.0, to as f32, day_b / 2.0];
    let mut invalid = pair(g, middle, 0.0);
    invalid[0] = f32::NAN;
    b.set_transfers(&invalid);
    assert!(b.xfer.is_empty());
    b.set_transfers(&[pair(f, middle, 0.0), pair(g, e, 1.0)].concat());
    assert_eq!(b.hour(&w.net, &w.svc, epoch)[4], 0.0);
    b.set_transfers(&[pair(g, middle, 0.0), pair(g, middle, 1.0)].concat());
    let after = b.hour(&w.net, &w.svc, epoch);
    let parts = |h: &[f32]| {
        let (nt, nl, nq, ne) = (h[0] as usize, h[1] as usize, h[2] as usize, h[3] as usize);
        let q0 = 5 + 2 * nt + nl;
        let e0 = q0 + nq * QUEUE_STRIDE;
        (h[..q0].to_vec(), h[q0..e0].to_vec(), h[e0..e0 + 2 * ne].to_vec(), h[e0 + 2 * ne..e0 + 2 * ne + 2 * h[4] as usize].to_vec())
    };
    let (ta, qa, ea, pa) = parts(&before);
    let (tb, qb, eb, pb) = parts(&after);
    // T-1124: every pulse comes from G, a 65 s walk
    let (nq, ne, np) = (after[2] as usize, after[3] as usize, after[4] as usize);
    let s0 = 5 + 2 * after[0] as usize + after[1] as usize + nq * QUEUE_STRIDE + 2 * ne + 2 * np + ne;
    assert!(after[s0..s0 + 2 * np].chunks(2).all(|c| c[0] == g as f32 && (c[1] - 65.0).abs() < 0.01));
    // the trains' loads and every train leaving a platform are as before
    assert_eq!(ta[..4], tb[..4]);
    assert_eq!(ta[5..], tb[5..]);
    assert_eq!(ea, eb);
    assert!(pa.is_empty() && !pb.is_empty());
    let mut seen = 0;
    for (x, y) in qa.chunks(QUEUE_STRIDE).zip(qb.chunks(QUEUE_STRIDE)) {
        assert_eq!(x[..4], y[..4]);
        assert_eq!(x[5..10], y[5..10]); // left behind, waits, the hour's arrivals, events
        if x[1] as u32 != l1 || x[0] as u32 != w.svc.lines[l1 as usize].runs[0].nodes[w.svc.lines[l1 as usize].runs[0].stop_idx[1] as usize] {
            assert_eq!(x[4], y[4]);
            assert_eq!(y[11], 0.0);
            continue;
        }
        seen += 1;
        // at B: half arrive steadily, half in four pulses an hour, one per line 2 train
        assert!((y[4] - x[4] / 2.0).abs() < 1e-6, "{} {}", x[4], y[4]);
        let p = &pb[y[10] as usize * 2..(y[10] + y[11]) as usize * 2];
        let hour: Vec<&[f32]> = p.chunks(2).filter(|c| c[0] >= 0.0 && c[0] < 3600.0).collect();
        assert_eq!(hour.len(), 4);
        // T-1793: between two departures with a pulse in them the crowd gains what the account has arriving, the pulses
        // scaled to fit (a window with none keeps the steady share)
        let arr = &b.accounts[0][l1 as usize].as_ref().unwrap().runs[x[2] as usize].arrivals[1];
        let ev = &eb[y[8] as usize * 2..(y[8] + y[9]) as usize * 2];
        let mut cuts: Vec<f64> = ev.chunks(2).map(|c| c[0] as f64).chain([0.0, 3600.0]).filter(|&t| t >= ev[0] as f64 && t <= ev[ev.len() - 2] as f64).collect();
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        for w in cuts.windows(2) {
            let pulses: f64 = p.chunks(2).filter(|c| c[0] as f64 > w[0] && c[0] as f64 <= w[1]).map(|c| c[1] as f64).sum();
            if pulses == 0.0 {
                continue;
            }
            let got = y[4] as f64 * (w[1] - w[0]) + pulses;
            let want = arr.cum(epoch + w[1]) - arr.cum(epoch + w[0]);
            assert!((got - want).abs() < 0.01 * want.max(1.0), "{got} {want} {w:?}");
        }
        // before the hour, only after the last train to leave before it
        let since = eb[y[8] as usize * 2];
        assert!(p.chunks(2).all(|c| c[0] > since && c[0] < 3600.0));
        // each a 65 s walk (60 m x 1.3 at 1.2 m/s) after a line 2 train reaches G
        let g_t: Vec<f64> = {
            let ra = &b.accounts[0][l2 as usize].as_ref().unwrap().runs[0];
            let m = ra.trains.deps.len();
            let ts = ra.stop_times(2);
            (0..m).map(|j| ts.at(j)).collect::<Vec<f64>>()
        };
        let h0 = epoch.rem_euclid(DAY);
        for c in &hour {
            let t = c[0] as f64 - 65.0 + h0;
            assert!(g_t.iter().any(|&x| (x - t).abs() < 0.01), "{}", c[0]);
        }
    }
    assert_eq!(seen, 2);
}

#[test]
fn the_hour_lines_up_with_the_drawn_trips() {
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [20000.0 * X, 2000.0 * X, 2000.0 * X, 2000.0 * X, 100.0 * X]));
    let epoch = 3.0 * DAY + 8.0 * 3600.0;
    let out = b.hour(&w.net, &w.svc, epoch);
    let trips = w.svc.trips(&w.net, epoch, epoch + 3600.0);
    let (nt, nl, nq, ne, np) = (out[0] as usize, out[1] as usize, out[2] as usize, out[3] as usize, out[4] as usize);
    assert_eq!(nt, trips.len());
    assert_eq!(np, 0); // no transfers set
    let tail = 5 + 2 * nt + nl + nq * QUEUE_STRIDE + ne * 2;
    let nf = out[tail + ne] as usize;
    assert_eq!(out.len(), tail + ne + 1 + nf * 4);
    assert!(nf >= 1, "riders left behind at every train: a crowded stretch (T-1125, T-2236)");
    let peaks = &out[tail + ne + 1 + nf * 2..tail + ne + 1 + nf * 3];
    assert!(peaks.iter().all(|&s| s as f64 >= CROWDED_FROM && s <= 1.501), "{peaks:?} (T-2236)");
    let hours = &out[tail + ne + 1 + nf * 3..];
    assert!(hours.iter().all(|&h| (0.0..24.0).contains(&h) && h.fract() == 0.0), "{hours:?} (T-2236)");
    // T-1123: each train stops before it leaves, never before the train ahead left
    let (ev, arr) = (&out[tail - ne * 2..tail], &out[tail..tail + ne]);
    for e in 0..ne {
        assert!(arr[e] <= ev[e * 2], "{e}: {} {}", arr[e], ev[e * 2]);
    }
    let offs: Vec<f32> = out[5..5 + 2 * nt].chunks(2).map(|c| c[0]).collect();
    assert!(offs.iter().all(|&o| o >= 0.0));
    let run_s = w.svc.lines[l as usize].runs[0].prof[HIGH].duration as f32;
    assert!(out[5..5 + 2 * nt].chunks(2).all(|c| c[1] == run_s), "{:?} {run_s}", &out[5..9]);
    let out = &out[nt + 1..]; // the rest as if one number per trip and a 4-number header
    let loads = &out[4 + nt..4 + nt + nl];
    for (t, o) in trips.iter().zip(offs.iter().copied()) {
        let own = b.trip_account(t.line, t.run as usize, t.dep, t.day).unwrap();
        let o = o as usize;
        if t.run == 0 {
            assert_eq!(&loads[o..o + 2], &own[0..2]);
        } else {
            assert_eq!(loads[o], own[1]);
            assert_eq!(loads[o + 1], own[0]);
        }
    }
    // platforms: A and C have riders (the line's two boarding stops), B none
    assert_eq!(nq, 2);
    let qs = &out[4 + nt + nl..4 + nt + nl + nq * QUEUE_STRIDE];
    let ev = &out[4 + nt + nl + nq * QUEUE_STRIDE..];
    for q in qs.chunks(QUEUE_STRIDE) {
        let (first, count) = (q[8] as usize, q[9] as usize);
        assert!(count >= 11, "{count}"); // 10 an hour, one before and one after
        let e = &ev[first * 2..(first + count) * 2];
        assert!(e[0] < 0.0 && e[(count - 1) * 2] >= 3600.0);
        assert!(e.chunks(2).all(|p| p[1] > 0.0)); // people left behind at every train
        assert!(q[5] > 0.0);
        assert!((q[7] - 20000.0 * X).abs() < 1.0); // flat shape: 30,000 this hour
    }

    let ls = w.svc.lines.make_mut(l as usize);
    ls.train = Some(TrainType::Cabin);
    ls.cars = 1;
    ls.car_crush = 10.0;
    let acc = b.accounts[0][l as usize].as_mut().unwrap();
    acc.whole = None;
    for run in Arc::make_mut(&mut acc.runs) {
        run.hour_load.fill(0.0);
    }
    for (mean, marked) in [(7.0, false), (9.0, false), (9.5, true), (9.6, true), (10.0, true)] {
        let acc = b.accounts[0][l as usize].as_mut().unwrap();
        Arc::make_mut(&mut acc.runs)[0].hour_load[8] = mean;
        let shares = Boarding::stretch_hours(acc, &w.svc.lines[l as usize]);
        assert_eq!(shares[8], mean as f64 / 10.0);
        let hour = b.hour_whole(&w.net, &w.svc, epoch, &[]);
        if marked {
            assert_eq!(&hour[hour.len() - 5..], &[1.0, l as f32, 0.0, mean / 10.0, 8.0]);
        } else {
            assert_eq!(hour.last(), Some(&0.0));
        }
    }
}

#[test]
fn a_new_lines_platforms_fill_from_when_its_trains_start() {
    // T-680: trains set on a line at 08:20; its platforms are empty then and fill at the
    // arrival rate, not with everyone who would have arrived in the six hours before
    let (mut w, l) = setup(0.0);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [3000.0, 2000.0, 2000.0, 2000.0, 100.0]));
    let now = 2.0 * DAY + 8.0 * 3600.0 + 1200.0;
    let before = w.svc.before_edit(&w.net, now, None);
    set_headway(&mut w, l, [10.0, 5.0, 2.5]);
    w.svc.note_changes(&w.net, &before, now);
    let epoch = now - 1200.0;
    let out = b.hour(&w.net, &w.svc, epoch);
    let (nt, nl, nq) = (out[0] as usize, out[1] as usize, out[2] as usize);
    let q0 = 5 + 2 * nt + nl;
    let ev = &out[q0 + nq * QUEUE_STRIDE..];
    assert_eq!(nq, 2);
    for q in out[q0..q0 + nq * QUEUE_STRIDE].chunks(QUEUE_STRIDE) {
        let (rate, first, count) = (q[4], q[8] as usize, q[9] as usize);
        let e = &ev[first * 2..(first + count) * 2];
        // as game/boarding.ts's crowdAt: the last train to leave at or before t, plus arrivals
        let crowd = |t: f32| {
            let j = e.chunks(2).rposition(|p| p[0] <= t).unwrap_or(0);
            e[j * 2 + 1] + (t - e[j * 2]).max(0.0) * rate
        };
        let mut t = 1200.0f32;
        while t <= 3600.0 {
            assert!(crowd(t) <= rate * (t - 1200.0) + 1.0, "{} waiting at {t} s of the hour, {} a second", crowd(t), rate);
            t += 30.0;
        }
        assert!(crowd(1199.0) < 1.0);
        // riders arriving this hour: from 08:20 only
        assert!((q[7] - 3000.0 * 40.0 / 60.0).abs() < 1.0, "{}", q[7]);
    }
    // the line's riders today: those since 08:20 at most
    let today = b.today(&w.net, &w.svc, now + 1800.0);
    assert!(today[3] <= 2.0 * 3000.0 * 0.5 + 1.0, "{} riders today", today[3]);
    assert!(today[3] > 0.0);
}

#[test]
fn a_night_with_no_trains_draws_the_crowd_the_first_train_finds() {
    // T-5903: no trains 00:00-06:00; the crowd drawn at A as the first train leaves is the one the account boards on it,
    // not the hour's steady rate over the whole night
    let mut w = world();
    let (a, b_, c) = (node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 6000.0, 0.0, 0));
    edge(&mut w, a, b_, &[], 0).unwrap();
    edge(&mut w, b_, c, &[], 0).unwrap();
    for n in [a, b_, c] {
        station(&mut w, n, 200);
    }
    let l = headway_line(&mut w, &[a, b_, c], [6.0, 3.0, 0.0]);
    let mut b = Boarding::default();
    b.set_riders(&riders(l, [500.0, 200.0, 500.0, 200.0, 100.0]));
    let at = |b: &mut Boarding, epoch: f64| {
        let out = b.hour(&w.net, &w.svc, epoch);
        let (nt, nl, nq) = (out[0] as usize, out[1] as usize, out[2] as usize);
        let q0 = 5 + 2 * nt + nl;
        let ev = out[q0 + nq * QUEUE_STRIDE..].to_vec();
        let q = out[q0..q0 + nq * QUEUE_STRIDE].chunks(QUEUE_STRIDE).find(|q| q[0] as u32 == a && q[2] == 0.0).unwrap().to_vec();
        (q, ev)
    };
    let mut epoch = 2.0 * DAY + 5.0 * 3600.0;
    let (mut q, mut ev) = at(&mut b, epoch);
    // the first event inside the hour: the second of the platform's, its first being the last train before
    if q[9] < 3.0 || ev[(q[8] as usize + 1) * 2] >= 3600.0 {
        epoch += 3600.0;
        (q, ev) = at(&mut b, epoch);
    }
    let e = &ev[q[8] as usize * 2..(q[8] + q[9]) as usize * 2];
    assert!(e[0] < 0.0, "the last train before the hour left before it: {}", e[0]);
    let t = e[2];
    let found = b.trip_account(l, 0, epoch + t as f64, w.svc.trip_day(&w.net, l as usize, 0, epoch + t as f64)).unwrap()[0] + e[3];
    let drawn = q[12] + q[4] * t;
    assert!(q[12] > 0.0, "riders wait when the hour starts");
    assert!((drawn - found).abs() <= 0.1 * found, "drawn {drawn} at {t} s, the account's {found}");
}

#[test]
fn a_long_lines_opening_day_runs_as_full_as_the_next() {
    // T-848: 11 stops 10 km apart, opened at 07:20; each stop's riders ride one stop, half a
    // train's room a train at 4 an hour, so on a steady day nobody is left behind
    let mut w = world();
    let n = 11;
    let s: Vec<u32> = (0..n).map(|i| node(&mut w, i as f64 * 10_000.0, 0.0, 0)).collect();
    for i in 1..n {
        edge(&mut w, s[i - 1], s[i], &[], 0).unwrap();
    }
    for &x in &s {
        station(&mut w, x, 200);
    }
    let l = line(&mut w, &s, [0.0, 0.0, 0.0]);
    let rate = 0.5 * 4.0 * w.svc.lines[l as usize].crush() as f32;
    let mut v = vec![1.0; PERIODS];
    v.extend([l as f32, n as f32, n as f32]);
    v.extend([0.0; 2 * PERIODS]);
    for p in 0..PERIODS {
        let x = rate * (PERIOD_HOURS[p].1 - PERIOD_HOURS[p].0) as f32;
        let board: Vec<f32> = (0..2 * n).map(|k| if k % n + 1 < n { x } else { 0.0 }).collect();
        let alight: Vec<f32> = (0..2 * n).map(|k| if k % n > 0 { x } else { 0.0 }).collect();
        v.extend(board);
        v.extend(alight);
    }
    let mut b = Boarding::default();
    b.set_riders(&v);
    let now = 2.0 * DAY + 7.0 * 3600.0 + 1200.0;
    let before = w.svc.before_edit(&w.net, now, None);
    set_headway(&mut w, l, [4.0, 4.0, 4.0]);
    w.svc.note_changes(&w.net, &before, now);
    b.ensure(&w.net, &w.svc);
    // the opening day itself: no whole day is worked out here
    let opening = Boarding::crowding(b.accounts[0][l as usize].as_ref().unwrap(), &w.svc.lines[l as usize]).concat();
    // the stop before the far end opens with its first train, about 50 minutes on
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    assert!(ra.stop_open[n - 2] > now + 2400.0 && ra.stop_open[n - 2] - ra.stop_open[0] > 2400.0, "{:?}", ra.stop_open);
    let today = b.today(&w.net, &w.svc, now + 2.0 * 3600.0);
    let later = now + DAY + 3600.0;
    w.svc.prune_eras(&w.net, later);
    b.ensure(&w.net, &w.svc);
    let steady = b.line_periods(&w.svc, l as usize, 0);
    let row = |v: &[f64], p: usize| v[p * PERIOD_STRIDE..p * PERIOD_STRIDE + 5].to_vec();
    for p in 0..PERIODS {
        let (o, s) = (row(&opening, p), row(&steady, p));
        assert!(s[3] < 1.0, "steady period {p}: {s:?}");
        assert!(o[3] < 1.0 && o[4] < 60.0, "opening period {p} leaves riders behind: {o:?}");
        // the same riders; the opening day has no trains in the hours before 07:20
        assert_eq!(o[2], s[2]);
        assert!(o[0] <= s[0]);
    }
    assert!(row(&opening, 0)[0] < row(&steady, 0)[0]);
    // the first two hours: no one left behind, and riders counted only from each stop's opening
    assert!(today[5] < 1.0, "{} left behind", today[5]);
    assert!(today[3] > 0.0 && today[3] < 2.0 * 3600.0 * rate as f64 * 2.0 * (n - 1) as f64 / 3600.0, "{} riders", today[3]);
}


/// T-3939: the sparse queues read back every trip and stop's numbers to the bit.
#[test]
fn queues_read_back_to_the_bit() {
    let n = 200;
    let q: Vec<f32> = (0..n).map(|i| match i % 7 { 0 => 1.5 + i as f32, 3 => -0.0, 5 => 1e-30, _ => 0.0 }).collect();
    let g: Vec<f32> = (0..n).map(|i| if i % 11 == 4 { 0.25 * i as f32 } else { 0.0 }).collect();
    let l: Vec<f32> = (0..n).map(|i| if i % 13 == 6 { 0.5 * i as f32 } else { 0.0 }).collect();
    let s = Queues::new(&q, &g, &l);
    for i in 0..n {
        assert_eq!(s.q_after(i).to_bits(), q[i].to_bits(), "q at {i}");
        assert_eq!(s.gone(i).to_bits(), g[i].to_bits(), "gone at {i}");
        assert_eq!(s.left(i).to_bits(), l[i].to_bits(), "left at {i}");
    }
    assert_eq!(s.kept(), (0..n).filter(|&i| q[i].to_bits() != 0 || g[i].to_bits() != 0 || l[i].to_bits() != 0).count());
    let empty = Queues::new(&[], &[], &[]);
    assert_eq!(empty.q_after(0), 0.0);
}

/// T-4184: a run's stop order reads back the same in 16 and 32 bits, and takes the wide form only past 65,536 departures.
#[test]
fn trip_order_reads_back_in_both_widths() {
    let (trips, stops) = (70_000usize, 2usize);
    let mut short = TripOrder::zeros(stops * 1000, 1000);
    let mut wide = TripOrder::zeros(stops * trips, trips);
    assert!(matches!(short, TripOrder::Short(_)) && matches!(wide, TripOrder::Wide(_)));
    assert!(matches!(TripOrder::zeros(4, 1 << 16), TripOrder::Short(_)));
    for i in 0..stops * 1000 {
        short.set(i, (i * 7 % 1000) as u32);
    }
    for i in 0..stops * trips {
        wide.set(i, (i * 7 % trips) as u32);
    }
    for k in 0..stops {
        let (s, w) = (short.slice(k * 1000, (k + 1) * 1000), wide.slice(k * trips, (k + 1) * trips));
        assert_eq!((s.len(), w.len()), (1000, trips));
        for i in 0..1000 {
            assert_eq!(s.get(i), (k * 1000 + i) * 7 % 1000);
            assert_eq!(short.try_get(k * 1000 + i), Some(s.get(i)));
        }
        for i in 0..trips {
            assert_eq!(w.get(i), (k * trips + i) * 7 % trips);
        }
    }
    assert_eq!(short.try_get(stops * 1000), None);
    assert_eq!((short.heap_bytes(), wide.heap_bytes()), (stops * 1000 * 2, stops * trips * 4));
}

/// The past day as read before T-4281 (every departure at every stop, nothing kept), the oracle for `window`: its
/// counts and times must match `window`'s, its sums to rounding (`window` sums riders gone and left per stop).
fn old_window(b: &Boarding, svc: &Service, t: f64, past: bool) -> Vec<f64> {
    #[derive(Default)]
    struct Tally {
        stops: Vec<f64>,
        boarded: f64,
        left: f64,
        came: f64,
        fullest: f64,
        full: Vec<f64>,
        trains: f64,
    }
    fn tally(acc: &LineAccount, ls: &LineSvc, from: f64, to: f64, off: f64, day0: f64, w: &mut Tally) {
        let cap = ls.crush();
        let n = w.stops.len();
        for (r, ra) in acc.runs.iter().enumerate() {
            let m = ra.trains.deps.len();
            if m == 0 || ra.n != n {
                continue;
            }
            let open = ra.open - day0;
            let line_from = if open > from { open - 1e-6 } else { from };
            for k in 0..n {
                let open = ra.stop_open.get(k).map_or(open, |o| o - day0);
                let from = if open > from { open - 1e-6 } else { from };
                let arr = &ra.arrivals[k];
                let ts = ra.stop_times(k);
                let ord = ts.ord;
                let q = |j: usize| ra.queues.q_after(ord.get(j) * n + k) as f64;
                let lo = ts.partition_point(|s| s <= from);
                let done = ts.partition_point(|s| s <= to);
                if done <= lo {
                    continue;
                }
                let (t_before, q_before) = if lo > 0 { (ts.at(lo - 1), q(lo - 1)) } else { (ts.at(m - 1) - DAY, q(m - 1)) };
                let last = done - 1;
                let c_before = arr.cum(t_before);
                let mut b = (arr.cum(ts.at(last)) - q(last)) - (c_before - q_before);
                let mut c_start = c_before;
                let (mut prev, mut q_prev, mut c_prev) = (t_before, q_before, c_before);
                for j in lo..done {
                    let tj = ts.at(j);
                    let c_j = arr.cum(tj);
                    if prev < open && open <= tj {
                        b -= q_prev + arr.cum(open) - c_prev;
                        c_start = arr.cum(open);
                    }
                    let i = ord.get(j) * n + k;
                    w.left += ra.queues.left(i) as f64;
                    b -= ra.queues.gone(i) as f64;
                    (prev, q_prev, c_prev) = (tj, q(j), c_j);
                }
                w.came += (arr.cum(ts.at(last)) - c_start).max(0.0);
                let b = b.max(0.0);
                w.stops[if r == 0 { k } else { n - 1 - k }] += b;
                w.boarded += b;
            }
            for j in 0..m {
                let (mut best, mut at_t, mut seen) = (0.0f64, f64::NAN, false);
                for k in 0..n {
                    let o = ra.stop_dep_of(j).get(k).copied().unwrap_or(0.0);
                    let s = (ra.trains.deps[j] + o).rem_euclid(DAY);
                    let from = ra.stop_open.get(k).map_or(line_from, |o| if o - day0 > line_from { o - day0 - 1e-6 } else { line_from });
                    if s > to || s <= from {
                        continue;
                    }
                    seen = true;
                    let v = ra.load[j * n + k] as f64;
                    if v > best {
                        best = v;
                        at_t = s;
                    }
                }
                w.fullest = w.fullest.max(best / cap);
                if seen {
                    w.trains += 1.0;
                }
                if best >= cap - 0.5 && !at_t.is_nan() {
                    w.full.push(at_t + off);
                }
            }
        }
    }
    fn under_way(acc: &LineAccount, ls: &LineSvc, tod: f64) -> (f64, f64) {
        let cap = ls.crush();
        let (mut on, mut packed) = (0.0, 0.0);
        for (r, ra) in acc.runs.iter().enumerate() {
            let n = ra.n;
            for j in 0..ra.trains.deps.len() {
                let lv = ra.trains.levels[j] as usize;
                let span = if ls.is_loop() {
                    ls.round_trip[lv] / ls.live_runs() as f64
                } else {
                    ls.runs[r].prof[lv].duration + ((ls.round_trip[lv] - ls.runs[0].prof[lv].duration - ls.runs[1].prof[lv].duration) / 2.0).max(0.0)
                };
                if (tod - ra.trains.deps[j]).rem_euclid(DAY) >= span {
                    continue;
                }
                on += 1.0;
                if ra.load[j * n..(j + 1) * n].iter().any(|&v| v as f64 >= cap - 0.5) {
                    packed += 1.0;
                }
            }
        }
        (on, packed)
    }
    let mut out = vec![0.0];
    let mut count = 0;
    let nl = b.accounts.iter().map(|a| a.len()).max().unwrap_or(0);
    for l in 0..nl {
        let Some(ls) = svc.lines.get(l) else { continue };
        let t = t + ls.shift;
        let tod = t.rem_euclid(DAY);
        let Some(Some(acc)) = b.accounts[b.kind_at(t, l)].get(l) else { continue };
        let n = acc.runs[0].n;
        let mut w = Tally { stops: vec![0.0f64; n], ..Default::default() };
        if past {
            if let Some(Some(ya)) = b.accounts[b.kind_at(t - DAY, l)].get(l) {
                if ya.runs[0].n == n {
                    tally(ya, ls, tod, DAY, -DAY, t - tod - DAY, &mut w);
                }
            }
        }
        tally(acc, ls, f64::NEG_INFINITY, tod, 0.0, t - tod, &mut w);
        let Tally { stops, boarded, left, came, fullest, mut full, trains } = w;
        full.sort_by(f64::total_cmp);
        let mut spans: Vec<(f64, f64)> = vec![];
        for &s in &full {
            match spans.last_mut() {
                Some(p) if s - p.1 <= 1800.0 => p.1 = s,
                _ => spans.push((s, s)),
            }
        }
        out.extend([l as f64, n as f64, boarded, full.len() as f64, left, fullest, spans.len() as f64]);
        for (a, b) in spans {
            out.extend([a, b]);
        }
        out.extend(stops);
        let (on, packed) = under_way(acc, ls, tod);
        out.extend([on, packed, trains]);
        let p = period_at(tod);
        let c = Boarding::crowding(acc, ls)[p];
        let pk = Boarding::period_peaks(acc, ls);
        let s = pk.len() / PERIODS;
        let peak = pk[p * s..(p + 1) * s].iter().fold(0.0f64, |a, &b| a.max(b));
        out.extend([c[9], c[10], c[5], came, peak]);
        count += 1;
    }
    out[0] = count as f64;
    out
}

/// T-4281: the past day and today so far moved along as the clock runs equal a whole read to the bit at time `t` (an
/// ask moves each line's kept block on from the last ask), and with `old`, the reads before T-4281 to rounding. Those
/// placed a train's stop by `(deps + o).rem_euclid(DAY)` where the stops' own order (and now the trains too) has
/// `RunAccount::leaves`, which can differ in the last bit: at a departure's exact time the two can count it apart.
fn moved_along_equals_whole(b: &Boarding, net: &Network, svc: &Service, t: f64, what: &str, old: bool) {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for past in [true, false] {
        let (got, whole) = (b.window(net, svc, t, past, true), b.window(net, svc, t, past, false));
        assert_eq!(bits(&got), bits(&whole), "{what}, t {t:?}, past {past}: kept against whole");
        if !old {
            continue;
        }
        let old = old_window(b, svc, t, past);
        assert_eq!(whole.len(), old.len(), "{what}, t {t:?}, past {past}: {whole:?} against {old:?}");
        for (i, (a, o)) in whole.iter().zip(&old).enumerate() {
            assert!((a - o).abs() <= 1e-9 * o.abs().max(1.0), "{what}, t {t:?}, past {past}: [{i}] {a} against {o} before");
        }
    }
}

/// `moved_along_equals_whole` at each of `tods` on the day starting at game time `day` (in order, as the clock runs),
/// and midway to the next one a millisecond or more on, with the reads before T-4281 too.
fn sweep(b: &Boarding, net: &Network, svc: &Service, day: f64, tods: &[f64], what: &str) {
    for (i, &s) in tods.iter().enumerate() {
        moved_along_equals_whole(b, net, svc, day + s, what, false);
        let next = tods.get(i + 1).copied().unwrap_or(DAY);
        if next - s > 1e-3 {
            moved_along_equals_whole(b, net, svc, day + (s + next) / 2.0, what, true);
        }
    }
}

/// Every time of day a line's figures can change at, and a bit either side: each departure at each stop in any of its
/// accounts, each train going out of service, the periods' starts, midnight.
fn every_change(b: &Boarding, svc: &Service, l: u32) -> Vec<f64> {
    let mut out = vec![0.0, f64::next_up(0.0), f64::next_down(DAY)];
    for (a, _) in PERIOD_HOURS {
        let s = a * 3600.0;
        out.extend([s.next_down(), s, s.next_up()]);
    }
    let ls = &svc.lines[l as usize];
    for acc in b.accounts.iter().filter_map(|d| d.get(l as usize).and_then(|a| a.as_ref())) {
        for (r, ra) in acc.runs.iter().enumerate() {
            for k in 0..ra.n {
                let ts = ra.stop_times(k);
                for i in 0..ts.ord.len() {
                    let s = ts.at(i);
                    out.extend([s.next_down(), s, s.next_up()]);
                }
            }
            for (j, &d) in ra.trains.deps.iter().enumerate() {
                let lv = ra.trains.levels[j] as usize;
                let span = ls.runs[r].prof[lv].duration + ((ls.round_trip[lv] - ls.runs[0].prof[lv].duration - ls.runs[1].prof[lv].duration) / 2.0).max(0.0);
                let s = (d + span).rem_euclid(DAY);
                out.extend([s.next_down(), s, s.next_up()]);
            }
        }
    }
    out.retain(|&s| (0.0..DAY).contains(&s));
    out.sort_by(f64::total_cmp);
    out.dedup();
    out
}

/// T-4281: while the clock runs, each ask moves the kept blocks on by the departures passed since the last ask: equal to
/// a whole read at every departure and a bit either side, over a Friday into a Saturday (the weekend's account), on a
/// line whose peak trains leave riders behind and turn riders away, and after the clock goes back, the service changes
/// ahead of its account and the account is worked out again.
#[test]
fn past_day_moved_along_equals_a_whole_read() {
    let (mut w, l) = setup(10.0);
    let mut b = Boarding::default();
    b.set_riders_day(&riders(l, [20000.0 * X, 2000.0 * X, 2000.0 * X, 2000.0 * X, 100.0 * X]), 0);
    b.set_riders_day(&riders(l, [3000.0 * X, 9000.0 * X, 2000.0 * X, 2000.0 * X, 100.0 * X]), 1);
    b.ensure(&w.net, &w.svc);
    let ra = &b.accounts[0][l as usize].as_ref().unwrap().runs[0];
    assert!(ra.queues.kept() > 0 && ra.load.iter().any(|&v| v as f64 >= w.svc.lines[l as usize].crush() - 0.5), "the line leaves riders behind");
    let tods = every_change(&b, &w.svc, l);
    let fri = 5.0 * DAY;
    assert_eq!((day_kind_at(fri + 3600.0), day_kind_at(fri + DAY + 3600.0)), (0, 1));
    for d in [fri, fri + DAY] {
        sweep(&b, &w.net, &w.svc, d, &tods, "Friday into Saturday");
    }
    let t = fri + 9.0 * 3600.0;
    moved_along_equals_whole(&b, &w.net, &w.svc, t, "the clock back a day", true);
    moved_along_equals_whole(&b, &w.net, &w.svc, t - 60.0, "the clock back a minute", true);
    set_headway(&mut w, l, [20.0, 10.0, 5.0]);
    moved_along_equals_whole(&b, &w.net, &w.svc, t + 60.0, "the service changed, its account not yet", true);
    b.ensure(&w.net, &w.svc);
    moved_along_equals_whole(&b, &w.net, &w.svc, t + 120.0, "the account worked out again", true);
    let after: Vec<f64> = every_change(&b, &w.svc, l).into_iter().filter(|&s| s > 9.0 * 3600.0 + 120.0).collect();
    sweep(&b, &w.net, &w.svc, fri, &after, "after the account was worked out again");
}

/// T-4281: a line on London's time (five hours ahead of the game clock) moved along through its own midnight, and a
/// line's opening day (its platforms empty before its first trains, T-680 and T-848) and the two days after it, while
/// the opening is within a day of the window, equal a whole read.
#[test]
fn past_day_moved_along_through_local_midnight_and_an_opening() {
    use crate::track::localtime::TimeZones;
    use crate::track::net::Network;
    use crate::track::world::TrackWorld;
    let mut net = Network::new(-73.985, 40.758, true);
    net.time_zones = TimeZones::from_table(&[-5.0, 120_000.0, -73.985, 40.758, -5.0, -79.3832, 43.6534, -5.0]);
    let mut w = TrackWorld::new(net);
    let k = 1.0 / (51.51f64 * std::f64::consts::PI / 180.0).cos();
    let (x, y) = w.net.frame().from_lonlat(-0.12, 51.51);
    let (x, y) = (quant(x), quant(y));
    let s: Vec<u32> = (0..3).map(|i| node(&mut w, x + i as f64 * 3000.0 * k, y, 0)).collect();
    edge(&mut w, s[0], s[1], &[], 0).unwrap();
    edge(&mut w, s[1], s[2], &[], 0).unwrap();
    for &n in &s {
        station(&mut w, n, 200);
    }
    let lon = line(&mut w, &s, [10.0, 5.0, 2.5]);
    assert_eq!(w.svc.lines[lon as usize].shift, 5.0 * 3600.0);
    let mut b = Boarding::default();
    b.set_riders_day(&riders(lon, [20000.0 * X, 2000.0 * X, 2000.0 * X, 2000.0 * X, 100.0 * X]), 0);
    b.ensure(&w.net, &w.svc);
    // London's midnight is 19:00 on the game clock: every change from 15:00 to 23:00 game time
    let mut game: Vec<f64> = every_change(&b, &w.svc, lon).iter().map(|&s| s - 5.0 * 3600.0).map(|g| if g < 0.0 { g + DAY } else { g }).filter(|g| (15.0 * 3600.0..23.0 * 3600.0).contains(g)).collect();
    game.sort_by(f64::total_cmp);
    sweep(&b, &w.net, &w.svc, 3.0 * DAY, &game, "London's midnight");

    // T-848's line: 11 stops 10 km apart, its trains set at 07:20 on day 2
    let mut w = world();
    let n = 11;
    let s: Vec<u32> = (0..n).map(|i| node(&mut w, i as f64 * 10_000.0, 0.0, 0)).collect();
    for i in 1..n {
        edge(&mut w, s[i - 1], s[i], &[], 0).unwrap();
    }
    for &x in &s {
        station(&mut w, x, 200);
    }
    let l = line(&mut w, &s, [0.0, 0.0, 0.0]);
    let mut v = vec![1.0; PERIODS];
    v.extend([l as f32, n as f32, n as f32]);
    v.extend([0.0; 2 * PERIODS]);
    // full trains at every stop all day: a trip over midnight takes in its stops after midnight first, and its fullest
    // is the first of the full ones by stop (the tie rule in `Run::advance`)
    for p in 0..PERIODS {
        let x = 20000.0 * X * (PERIOD_HOURS[p].1 - PERIOD_HOURS[p].0) as f32;
        v.extend((0..2 * n).map(|k| if k % n + 1 < n { x } else { 0.0 }));
        v.extend((0..2 * n).map(|k| if k % n > 0 { x } else { 0.0 }));
    }
    let mut b = Boarding::default();
    b.set_riders(&v);
    let now = 2.0 * DAY + 7.0 * 3600.0 + 1200.0;
    let before = w.svc.before_edit(&w.net, now, None);
    set_headway(&mut w, l, [4.0, 4.0, 4.0]);
    w.svc.note_changes(&w.net, &before, now);
    b.ensure(&w.net, &w.svc);
    assert!(b.accounts[0][l as usize].as_ref().unwrap().runs[0].open.is_finite());
    // the day around the opening has no trains in the hours before it, so a new line's figures by hour and
    // period wait for the whole day, which the account's own steps leave out; it is the one that stands once the change
    // is forgotten, and a later change keeps showing it until its own is in
    assert!(b.line_periods(&w.svc, l as usize, 0).is_empty());
    assert!(b.typical_step(&w.net, &w.svc, f64::INFINITY));
    let shown = b.line_periods(&w.svc, l as usize, 0);
    assert!(shown[shown.len() - 24..].iter().all(|&x| x > 0.0), "{:?}", &shown[shown.len() - 24..]);
    let mut settled = w.svc.clone();
    settled.prune_eras(&w.net, now + DAY);
    assert!(settled.eras_of(l as usize).is_empty());
    let mut after = Boarding::default();
    after.set_riders(&v);
    after.ensure(&w.net, &settled);
    assert_eq!(shown, after.line_periods(&settled, l as usize, 0));
    let tods = every_change(&b, &w.svc, l);
    // the opening is within a day of the window until day 5
    for d in [2.0, 3.0, 4.0, 5.0] {
        sweep(&b, &w.net, &w.svc, d * DAY, &tods, "an opening");
    }
    // a later change shows the last whole day until its own is in
    w.svc.prune_eras(&w.net, now + DAY);
    let before = w.svc.before_edit(&w.net, now + DAY, None);
    set_headway(&mut w, l, [8.0, 8.0, 8.0]);
    w.svc.note_changes(&w.net, &before, now + DAY);
    b.ensure(&w.net, &w.svc);
    assert_eq!(b.line_periods(&w.svc, l as usize, 0), shown, "the last whole day stands");
    assert!(b.typical_step(&w.net, &w.svc, f64::INFINITY));
    assert_ne!(b.line_periods(&w.svc, l as usize, 0), shown);
}

fn set_exact_runs_for(t: &mut crate::track::wasm::TrackApi, id: u32, fwd_stops: &[u32], back_stops: &[u32]) -> u32 {
    let net = &t.w.net;
    let Some(mut d) = net.line_data(id) else { return 1 };
    if !d.exact || d.bus.is_some() || d.ferry.is_some() || fwd_stops.len() < 2 || back_stops.len() < 2 {
        return 1;
    }
    d.circuit.set_runs(net, [fwd_stops, back_stops].map(|stops| stops.iter().map(|&s| crate::track::runs::RunStop::auto(s)).collect()));
    if !crate::track::net::CycleInput::on_track(net, id, &mut d, crate::track::net::View::Planned) {
        return 1;
    }
    d.circuit.each_stop(|rs| rs.pin = crate::track::runs::Pin::Pinned);
    t.run(crate::track::world::Op::Line { id, data: Some(d) })
}

/// T-6957 (docs/track-and-service.md "6.6 Boarding: each train's load, each platform's crowd"):
/// an asymmetric exact line whose two runs stop at different counts boards on each run's own stops,
/// counts both runs in `today`, places run 1's boardings at the matching run-0 station, and reports
/// run 1's queues in `boarding_hour_kept` with run 0's station offset (-1 when unshared).
#[test]
fn t6957_the_way_back_boards_on_its_own_stops() {
    use crate::track::wasm::test_util::scenes::double_line;

    for (label, fwd_kind) in [("n1 < n0", true), ("n1 > n0", false)] {
        let mut s = double_line();
        let l = s.line;
        assert_eq!(
            s.a.set_line_with_trains(l, &[s.west, s.mid, s.east], 4, 2, 1, 0, 0, "L".into()),
            0,
            "{label}: {}",
            s.a.issue_text()
        );
        assert_eq!(s.a.set_line_exact(l, true), 0, "{label}: {}", s.a.issue_text());
        let (fwd, back): (Vec<u32>, Vec<u32>) = if fwd_kind {
            (vec![s.west, s.mid, s.east], vec![s.east, s.west])
        } else {
            (vec![s.west, s.east], vec![s.east, s.mid, s.west])
        };
        assert_eq!(set_exact_runs_for(&mut s.a, l, &fwd, &back), 0, "{label}: {}", s.a.issue_text());
        let (n0, n1) = (fwd.len(), back.len());

        let r1_mid = if fwd_kind { 0.0f32 } else { 100.0f32 };
        let mut packed = vec![1.0f32; PERIODS];
        packed.extend([l as f32, n0 as f32, n1 as f32]);
        packed.extend([0.0; 2 * PERIODS]);
        for &(h0, h1) in PERIOD_HOURS.iter() {
            let dur = (h1 - h0) as f32;
            let (r0, r1, rm) = (200.0 * dur, 300.0 * dur, r1_mid * dur);
            let mut board = vec![0.0f32; n0 + n1];
            let mut alight = vec![0.0f32; n0 + n1];
            board[0] = r0;
            alight[n0 - 1] = r0;
            board[n0] = r1;
            if !fwd_kind {
                board[n0 + 1] = rm;
            }
            alight[n0 + n1 - 1] = r1 + rm;
            packed.extend(board);
            packed.extend(alight);
        }
        let mut b = Boarding::default();
        b.set_riders(&packed);
        b.ensure(&s.a.w.net, &s.a.w.svc);
        s.a.set_riders(packed, 0);
        while s.a.boarding_step(16) {}

        let acc = b.accounts[0][l as usize].as_ref().expect("asymmetric exact line has an account");
        let (ra0, ra1) = (&acc.runs[0], &acc.runs[1]);
        assert_eq!((ra0.n, ra1.n), (n0, n1), "{label}: per-run stop counts");
        assert!(ra0.boarded > 0.0 && ra1.boarded > 0.0, "{label}: both runs board ({}, {})", ra0.boarded, ra1.boarded);

        let v = s.a.today(2.0 * DAY + 23.999 * 3600.0);
        assert_eq!(v[0], 1.0, "{label}: one line in today");
        assert_eq!(v[1], l as f64);
        let want_n = if fwd_kind { n0 } else { n0 + 1 };
        assert_eq!(v[2], want_n as f64, "{label}: slot count includes way-back-only stops");
        let sum = ra0.boarded + ra1.boarded;
        assert!((v[3] - sum).abs() < 0.02 * sum, "{label}: today riders {} != sum {sum}", v[3]);
        let spans = v[7] as usize;
        let stops = &v[8 + 2 * spans..8 + 2 * spans + want_n];
        let slots_sum: f64 = stops.iter().sum();
        assert!((slots_sum - v[3]).abs() < 0.02 * v[3], "{label}: slot sum {slots_sum} != riders {}", v[3]);
        assert!((stops[0] - ra0.boarded).abs() < 0.02 * ra0.boarded, "{label}: West boardings {} != {}", stops[0], ra0.boarded);
        let east_want = ra1.boarded * (300.0 / (300.0 + r1_mid as f64));
        assert!((stops[n0 - 1] - east_want).abs() < 0.02 * east_want, "{label}: East boardings {} != {east_want}", stops[n0 - 1]);
        if !fwd_kind {
            let mid_want = ra1.boarded * (r1_mid as f64 / (300.0 + r1_mid as f64));
            assert!((stops[n0] - mid_want).abs() < 0.02 * mid_want, "{label}: Mid boardings {} != {mid_want}", stops[n0]);
        }
        let visits = s.a.line_visits(l);
        let visit_r1_places: Vec<Option<usize>> = visits
            .chunks_exact(7)
            .filter(|c| c[0] == 1.0)
            .map(|c| (c[1] >= 0.0).then_some(c[1] as usize))
            .collect();
        let (svc_slots, svc_n) = s.a.w.svc.lines[l as usize].back_slots(n0, n1);
        assert_eq!(svc_n, want_n, "{label}: back_slots total");
        assert_eq!(visit_r1_places, svc_slots, "{label}: line_visits run-1 places match back_slots");

        let h = s.a.boarding_hour_kept(2.0 * DAY + 8.0 * 3600.0);
        let (nt, nl, nq) = (h[0] as usize, h[1] as usize, h[2] as usize);
        let q0 = 5 + 2 * nt + nl;
        let east_s = s.a.w.svc.lines[l as usize].runs[0].stop_s[n0 - 1] as f32;
        let r1_queues: Vec<(u32, f32)> = (0..nq)
            .map(|k| &h[q0 + k * QUEUE_STRIDE..q0 + (k + 1) * QUEUE_STRIDE])
            .filter(|q| q[1] as u32 == l && q[2] as u32 == 1)
            .map(|q| (q[0] as u32, q[3]))
            .collect();
        let want_queues = if fwd_kind { vec![(s.east, east_s)] } else { vec![(s.east, east_s), (s.mid, -1.0)] };
        assert_eq!(r1_queues, want_queues, "{label}: run 1 queue offsets match run 0's station offsets (-1 when unshared)");
        assert!(!s.a.line_periods(l, 0).is_empty(), "{label}: line_periods present");
        assert!(!s.a.line_crowding_detail(l, 0).is_empty(), "{label}: line_crowding_detail present");
    }
}

/// T-6957 / T-6960 (docs/track-and-service.md "6.6 Boarding: each train's load, each platform's crowd"):
/// `stretch_cover`, `trip_loads`, `stretch_hours` and `line_crowding_detail` fill every run-0 stretch
/// covered by a return stretch when run 1 skips or splits a run-0 stretch, and match `n - 2 - j` when mirrored.
#[test]
fn t6957_return_trip_loads_cover_skipped_and_split_stretches() {
    use crate::track::wasm::test_util::scenes::double_line;

    for (label, fwd_kind) in [("skip (n1 < n0)", true), ("split (n1 > n0)", false)] {
        let mut s = double_line();
        let l = s.line;
        assert_eq!(
            s.a.set_line_with_trains(l, &[s.west, s.mid, s.east], 4, 2, 1, 0, 0, "L".into()),
            0,
            "{label}: {}",
            s.a.issue_text()
        );
        // Before making it asymmetric, mirrored stretch_cover matches n - 2 - j.
        assert_eq!(s.a.w.svc.lines[l as usize].stretch_cover(1, 3), vec![1..2, 0..1]);
        assert_eq!(s.a.set_line_exact(l, true), 0, "{label}: {}", s.a.issue_text());
        let (fwd, back): (Vec<u32>, Vec<u32>) = if fwd_kind {
            (vec![s.west, s.mid, s.east], vec![s.east, s.west])
        } else {
            (vec![s.west, s.east], vec![s.east, s.mid, s.west])
        };
        assert_eq!(set_exact_runs_for(&mut s.a, l, &fwd, &back), 0, "{label}: {}", s.a.issue_text());
        let (n0, n1) = (fwd.len(), back.len());
        let s0 = n0 - 1;
        let cover = s.a.w.svc.lines[l as usize].stretch_cover(1, n1);
        if fwd_kind {
            assert_eq!(cover, vec![0..2], "{label}: East->West covers both run-0 stretches");
        } else {
            assert_eq!(cover, vec![0..1, 0..1], "{label}: East->Mid and Mid->West both cover run-0 stretch 0");
        }

        let mut packed = vec![1.0f32; PERIODS];
        packed.extend([l as f32, n0 as f32, n1 as f32]);
        packed.extend([0.0; 2 * PERIODS]);
        for &(h0, h1) in PERIOD_HOURS.iter() {
            let dur = (h1 - h0) as f32;
            let (r0, r1) = (200.0 * dur, 300.0 * dur);
            let mut board = vec![0.0f32; n0 + n1];
            let mut alight = vec![0.0f32; n0 + n1];
            board[0] = r0;
            alight[n0 - 1] = r0;
            board[n0] = r1;
            alight[n0 + n1 - 1] = r1;
            packed.extend(board);
            packed.extend(alight);
        }
        s.a.set_riders(packed, 0);
        while s.a.boarding_step(16) {}

        let epoch = 2.0 * DAY + 8.0 * 3600.0;
        let (from, to) = crate::track::service::hour_window(epoch);
        let trips = s.a.w.svc.trips(&s.a.w.net, from, to);
        let h = s.a.boarding_hour_kept(epoch);
        let nt = h[0] as usize;
        assert_eq!(nt, trips.len(), "{label}: trip count matches");
        let loads0 = 5 + 2 * nt;
        let mut r1_trips = 0usize;
        for (idx, tr) in trips.iter().enumerate() {
            if tr.line != l || tr.run != 1 {
                continue;
            }
            let off = h[5 + 2 * idx] as i32;
            assert!(off >= 0, "{label}: run 1 trip {idx} has loads");
            let slice = &h[loads0 + off as usize..loads0 + off as usize + s0];
            assert!(slice.iter().all(|&v| v > 0.0), "{label}: run 1 trip {idx} loads {slice:?} should be > 0 on every covered run-0 stretch");
            r1_trips += 1;
        }
        assert!(r1_trips > 0, "{label}: expected at least one run 1 trip in hour");

        // Crowding detail uses the same stretch cover: run 1 carries load on every covered run-0 stretch.
        let cd = s.a.line_crowding_detail(l, 0);
        assert_eq!(cd.len(), 4 + 2 * s0 * 48, "{label}: crowding detail length");
        for t in 0..s0 {
            let v = cd[4 + s0 * 48 + t * 24 + 8];
            assert!(v > 0.0, "{label}: run 1 crowding detail at stretch {t} hour 8 should be > 0, got {v}");
        }
    }
}

/// T-7151: the boarding account runs moved trains at their moved time (`draw`), so riders and trip loads follow a
/// train moved by hours into its new hour.
#[test]
fn a_moved_trains_boarding_follows_it_to_its_new_hour() {
    let (mut w, l) = setup(0.25);
    let t = w.svc.line_trips(&w.net, l as usize, 2.0 * DAY + 7.0 * 3600.0, 2.0 * DAY + 11.0 * 3600.0)
        .into_iter()
        .find(|t| t.run == 0)
        .expect("morning run 0 departure");
    let shift = 3.0 * 3600.0;
    let moved_at = t.dep + shift;
    assert_ne!(period_at(t.dep), period_at(moved_at), "shift crosses into another period");
    let op = w.move_op(l, 0, t.dep, shift).unwrap().unwrap();
    w.apply(op).unwrap();
    let mut b = Boarding::default();
    let mut per = [0.0f32; PERIODS];
    per[period_at(moved_at)] = 200.0;
    b.set_riders(&riders(l, per));
    b.ensure(&w.net, &w.svc);
    assert!(b.trip_account(l, 0, t.dep, t.day).is_none(), "no train left at unmoved time");
    let load = b.trip_account(l, 0, moved_at, t.day).expect("moved train has account at moved time");
    assert!(load[0] > 0.0, "moved train carries new period's riders: {load:?}");
    let epoch = (moved_at / 3600.0).floor() * 3600.0;
    let hr_trips = w.svc.trips(&w.net, epoch, epoch + 3600.0);
    let idx = hr_trips.iter().position(|x| x.line == l && x.run == 0 && (x.dep - t.dep).abs() < 0.5).expect("moved trip in new hour");
    let h = b.hour_whole(&w.net, &w.svc, epoch, &hr_trips);
    assert!(h[5 + 2 * idx] >= 0.0, "trip_loads finds moved trip in hour block");
}
