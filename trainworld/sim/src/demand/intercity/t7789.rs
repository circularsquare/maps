use super::super::days::{day_rate, OUT, WEEKDAY};
use super::super::lengths::survey_band;
use super::t2216::zone_island_packs;
use super::tests::{composition, rows_json};
use super::*;

/// `zone_island_packs` (place 0 with a zone on an island) and a fifth place, in place 0's country and about
/// 600 km from it: a faraway pair at home beside one abroad (0 and 2), and near pairs of both kinds.
fn packs() -> Vec<String> {
    let mut v = zone_island_packs();
    let mut p: serde_json::Value = serde_json::from_str(&v[1]).unwrap();
    p["place"] = 4.into();
    p["zone"] = "p4".into();
    p["frame"]["lon"] = 8.4.into();
    v.push(p.to_string());
    v
}
fn close(x: f64, y: f64) -> bool {
    (x - y).abs() <= 1e-9 * x.abs().max(y.abs())
}

/// docs/regional.md "Sites, pairs and what is solved": every way of counting a pair's longer trips gives the same trips, for near and faraway pairs, at home and
/// abroad: zone pairs, places, `TripPrep`, closed places, `place_trip_bands`, selections and `zone_legs`, and
/// the share between zones on two lands. A caller that leaves out `pair_rates` is off once a rate differs by pair.
#[test]
fn every_view_of_a_pair_counts_the_same_trips() {
    let packs = packs();
    let rows = rows_json(&packs);
    let open = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    let shut = IntercityApi::new(&composition(&packs[..1], Some(&rows))).unwrap();
    let (m, s) = (&open.m, &shut.m);
    let kinds: Vec<(bool, bool)> = (1..5).map(|j| (m.pr(0, j).home, m.pr(0, j).near)).collect();
    assert_eq!(kinds, [(true, true), (false, false), (true, true), (true, false)]);

    let prep = TripPrep::of(m);
    for i in 0..5 {
        for j in i..5 {
            let (mut sum, near) = (0., m.pr(i, j).near);
            for (a, za) in m.zones.iter().enumerate().filter(|(_, z)| z.place == i) {
                for (b, zb) in m.zones.iter().enumerate().filter(|(_, z)| z.place == j) {
                    if i == j && b <= a {
                        continue;
                    }
                    let t = m.eachway(za, zb);
                    assert_eq!(m.eachway_with(za, zb, m.curves(za, zb)).to_bits(), t.to_bits(), "{i}-{j}");
                    if !near || t >= m.rule.min_trips {
                        sum += t;
                    }
                }
            }
            let whole = m.place_eachway(i, j);
            assert!(whole > 0. || i == j, "{i}-{j} has trips");
            assert!(close(sum, whole), "{i}-{j}: zones {sum}, places {whole}");
            assert!(close(prep.trip(m, i, j), whole), "{i}-{j}: prep {}, places {whole}", prep.trip(m, i, j));
        }
    }
    for a in 0..m.zones.len() {
        m.zone_row_each(
            a,
            |b, t, res, _| {
                let (want, r) = m.eachway_split(&m.zones[a], &m.zones[b]);
                assert!(close(t, want) && close(res, r), "zones {a}-{b}: {t} {res}, {want} {r}");
            },
            |_, _| {},
        );
    }

    // from place 0 to places with no pack open
    let closed = s.closed_places(0, &[1, 2, 3, 4]);
    assert_eq!(closed.len(), 4);
    for c in &closed {
        let (mut sum, mut place) = (0., 0);
        for z in &s.zones {
            let (p, t, res) = c.eachway(s, z);
            assert!(close(t, s.zone_place_eachway(z, p)) && close(res, s.place_residents(z, p)), "to {p}");
            (sum, place) = (sum + t, p);
        }
        assert!(close(sum, m.place_eachway(0, place)), "0-{place}: zones {sum}, places {}", m.place_eachway(0, place));
    }

    // the residents' trips by distance: all of them the corridors', and a faraway place's the same open or closed
    let bands = |a: &IntercityApi, p: usize| a.place_trip_bands(p, WEEKDAY).long;
    let all: f64 = (0..5).map(|p| bands(&open, p).iter().flatten().sum::<f64>()).sum();
    let daily = m.cw.daily * day_rate(WEEKDAY, LONGER) as f64;
    assert!((all - daily).abs() <= 1e-6 * daily, "bands {all}, corridors {daily}");
    let (o, c) = (bands(&open, 0), bands(&shut, 0));
    for (scope, j) in [(1, 2), (0, 4)] {
        let b = survey_band(m.pr(0, j).km as f32);
        assert!(o[scope][b] > 0. && close(o[scope][b], c[scope][b]), "0-{j}: open {}, closed {}", o[scope][b], c[scope][b]);
    }

    // a selection of the whole place against its squares' own figures, its two ends apart
    let all_q = (1u32 << PERIODS) - 1;
    for (api, name) in [(&open, "open"), (&shut, "closed")] {
        let g = api.m.groups.iter().find(|g| api.m.zones[api.m.cell_zone[g.lo]].place == 0).unwrap();
        let xy: Vec<f32> = (0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect();
        for day in [WEEKDAY as u32, 1, OUT as u32] {
            let sel = api.unpack_selection(&api.selection_all_day(0, &xy, &vec![1f32; g.city.len()], &[], day, all_q));
            let legs = api.zone_legs_day(0, &xy, day, all_q, 1, false);
            for end in 0..2 {
                let want: f64 = (0..5).map(|p| selection::LEGS_OF_LONG * sel[1 + 8 * p + 4 * end]).sum();
                let got: f64 = legs.chunks_exact(8).map(|c| c[4 * end]).sum();
                assert!(want > 0. && (got - want).abs() <= 1e-6 * want, "{name} day {day} end {end}: squares {got}, selection {want}");
            }
        }
    }

    // the island zone's share of its place's trips, near and faraway
    let isle = &m.zones[m.comp_of_gid[m.places[0].off as usize + 1] as usize];
    for j in [1, 2, 4] {
        let (share, want) = (m.apart().cross[&(m.corridor(0, j) as u32)] as f64, m.zone_place_eachway(isle, j) / m.place_eachway(0, j));
        assert!((share - want).abs() < 1e-6, "0-{j}: {share} on two lands, {want}");
    }
}
