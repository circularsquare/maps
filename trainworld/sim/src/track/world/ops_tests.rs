use super::*;
use crate::track::runs::Pin;
use crate::track::wasm::test_util::scenes::node_station;

/// T-5600 stage 1: `Turned` gives `Op::Split` the ops its inline mirror (T-5591) gave, for a line whose data names the
/// turned node in `plats` and `ones` too: run stops there turned, side and slot place, and `plats` and `ones` left as
/// they were for `set_line` to rebuild; the station's `Slot`s mirrored the same way.
#[test]
fn t5600_turned_gives_the_inline_mirrors_ops() {
    let s = node_station();
    let net = &s.a.w.net;
    let count = net.edge_recs[s.xm as usize].n();
    let mut d = net.line_data(s.line).unwrap();
    for r in d.runs.iter_mut().flatten().filter(|r| r.node == s.mid && r.side == 1) {
        (r.place, r.pin) = (Some(0), Pin::Pinned);
    }
    d.plats.push((s.mid, 1, 0));
    d.ones.push((s.mid, 1));

    // the inline mirror as T-5591 wrote it
    let b_slots: Vec<u8> = net.station_data(s.mid).unwrap().at.all().filter_map(|a| match a { PlatformAt::Slot(x) => Some(*x), _ => None }).collect();
    let mirror = |x: u8| if b_slots.contains(&x) && x < count { count - 1 - x } else { x };
    let mut old = d.clone();
    for r in old.runs.iter_mut().flatten().filter(|r| r.node == s.mid && r.side < 2) {
        r.side = 1 - r.side;
        r.place = r.place.map(mirror);
    }
    let mut old_st = net.station_data(s.mid).unwrap();
    for a in old_st.at.all_mut() {
        if let PlatformAt::Slot(x) = a {
            *x = mirror(*x);
        }
    }

    let t = Turned::new(net, s.mid, count);
    let mut new = d.clone();
    t.line(&mut new);
    assert_ne!(new.runs, d.runs, "the stops turn");
    assert_eq!(new, old);
    assert_eq!(t.station(net), Some(Op::Station { node: s.mid, data: Some(old_st) }));
}
