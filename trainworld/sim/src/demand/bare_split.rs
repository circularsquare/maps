//! T-5451: how a pack's trips split on an empty network (no rail anywhere), for the Cities tab's country
//! rows (bin/zone_summary.rs writes it to local-splits.json). The same solve the demand worker runs to
//! open a zone bare (demandWorkerPacks.ts `solveBare`), with no attractions: they need each pack's lon/lat frame.

use super::{api::DemandApi, everyday::EverydayApi, network::PERIODS};

/// The walking and no-trip shares, in permille of all the average day's trips, with no rail.
pub fn bare_split(a: &mut DemandApi, mut e: Option<&mut EverydayApi>) -> [f64; 2] {
    let (f0, u0): (&[f32], &[u32]) = (&[], &[]);
    a.set_network(f0, u0, u0, f0, f0, f0, crate::demand::api::NetIn::none()).unwrap_or_else(|err| panic!("{err}"));
    if let Some(e) = e.as_mut() {
        e.set_network(f0, u0, u0, f0, f0, f0, crate::demand::api::NetIn::none()).unwrap_or_else(|err| panic!("{err}"));
    }
    // the slots that add up across populations: trips, walking, no trip (demandWorkerPacks.ts addSummary)
    let (mut trips, mut walk, mut none) = (0.0, 0.0, 0.0);
    for q in 0..PERIODS {
        a.solve(q);
        let mut parts = vec![a.summary(q)];
        if let Some(e) = e.as_mut() {
            e.solve(q);
            parts.push(e.summary(q));
        }
        for s in parts {
            trips += s.get(1).copied().unwrap_or(0.0);
            walk += s.get(3).copied().unwrap_or(0.0);
            none += s.get(13).copied().unwrap_or(0.0);
        }
    }
    if trips > 0.0 { [(1000.0 * walk / trips).round(), (1000.0 * none / trips).round()] } else { [0.0, 0.0] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demand::{kernel, pack, synth};

    /// The synthetic city's inner 12 km, gravity solved and shipped (as the demand api's tests' small pack).
    fn small_pack() -> (String, Vec<u8>) {
        let mut city = synth::synth_city(1).inner(12_000.0);
        let p = kernel::Params::default();
        let z = kernel::build_zones(&city, p.zone_m);
        let g = kernel::gravity(&z, &p, 100, 1e-5);
        city.gravity = Some(kernel::to_pack_gravity(&z, &g, &p));
        pack::write(&city)
    }

    /// The bare split is the figures a bare solve gives: the walkers and no-trip share of the same
    /// trips the pack's legs count (`info`), with nothing on rail.
    #[test]
    fn bare_split_is_the_bare_solves_figures() {
        let (h, b) = small_pack();
        let mut a = DemandApi::new(&h, &b).unwrap();
        let commute = a.info()[2];
        let [walk, none] = bare_split(&mut a, None);
        assert!(walk > 0.0 && walk + none < 1000.0, "{walk} {none}");
        let (mut trips, mut rail, mut walkers, mut stay) = (0.0, 0.0, 0.0, 0.0);
        for q in 0..PERIODS {
            let s = a.summary(q);
            trips += s[1];
            rail += s[2];
            walkers += s[3];
            stay += s[13];
        }
        assert_eq!(rail, 0.0);
        assert!((trips - 2.0 * commute).abs() < 1e-6 * trips, "{trips} trips from {commute} commuters");
        assert_eq!([(1000.0 * walkers / trips).round(), (1000.0 * stay / trips).round()], [walk, none]);
    }
}
