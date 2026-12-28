use crate::track::lv::Lv;
use super::frame::{merc_k, FrameKind};
use super::geom::{self, Corner, Pi};
use super::net::Network;
use super::params::*;
use super::tests::{cuts_gone_wrong, quarters};
use super::world::TrackWorld;

fn world_in(kind: FrameKind) -> TrackWorld {
    TrackWorld::new(Network::new_in(kind, -73.985, 40.758, true))
}

#[test]
fn t6145_a_clamped_corner_stored_back_keeps_its_arc() {
    let w = world_in(FrameKind::Merc);
    let (x, y) = w.net.frame().from_lonlat(-73.985, 40.758);
    let mut v = [
        Pi::new(x, y, 0.0, Lv::GROUND),
        Pi::new(x + 5000.0, y, 9000.0, Lv::GROUND),
        Pi::new(x + 10000.0, y + 6000.0, 0.0, Lv::GROUND),
    ];
    let midpoint = |f: &geom::Fit| {
        let arc = f.pieces.iter().find(|p| p.k != 0.0).unwrap();
        arc.at(arc.len / 2.0)
    };
    let f = geom::fit_in(&v, true);
    assert_eq!(f.clamped, [1]);
    v[1].radius = floor_mm(f.radius[1]);
    let g = geom::fit_in(&v, true);
    let (x0, y0, _) = midpoint(&f);
    let (x1, y1, _) = midpoint(&g);
    let gap = (x1 - x0).hypot(y1 - y0) / merc_k(y0);
    assert!(gap < QUANT, "arc middle moved {gap} m");
    assert!((g.tangent[1] - 5000.0).abs() < QUANT, "tangent {} m", g.tangent[1]);

    // T-7549: a 25 m curve at latitude 60 cut anywhere stays one: rounded down, its radius would be too small.
    let (x, y) = w.net.frame().from_lonlat(-73.985, 60.0);
    let k = merc_k(y);
    let (sin, cos) = 60_f64.to_radians().sin_cos();
    let corner = |dx: f64, dy: f64, r: f64| Corner::new(quant(x + dx * k), quant(y + dy * k), r);
    let tight = [corner(0.0, 0.0, 0.0), corner(60.0, 0.0, 25.0), corner(60.0 + 60.0 * cos, 60.0 * sin, 0.0)];
    let straight = 60.0 - 25.0 * 30_f64.to_radians().tan();
    let wrong = cuts_gone_wrong(|| world_in(FrameKind::Merc), &tight, quarters(straight + 2.1, straight + 24.0), None);
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}
