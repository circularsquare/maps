use super::*;
use crate::track::wasm::test_util::{draw_xo, scenes};

fn check(api: &TrackApi, line: u32) {
    let packed = api.line_polylines_of(&[line]);
    let table = api.line_places_of(&[line]);
    let end = 1 + packed[0] as usize * LINE_STRIDE;
    let mut next = 0;
    for row in packed[1..end].chunks_exact(LINE_STRIDE) {
        assert_eq!(row[LINE_STRIDE - 2] as usize, next);
        for _ in 0..row[LINE_STRIDE - 1] as usize {
            let offset = next * STRIDE;
            let p = &table[offset..offset + STRIDE];
            assert_eq!((p[0], p[1], p[14]), (2 * SCALE, SCALE, SCALE));
            assert_eq!((p[12], p[13], p[20], p[21]), (0, 0, 0, 3 * SCALE));
            next += 1;
        }
    }
    assert!(next > 0);
    assert_eq!(next * LINE_PT_STRIDE, packed.len() - end);
    assert_eq!(next * STRIDE, table.len());
}

#[test]
fn line_places_follow_double_single_and_folded_crossover_points() {
    let s = scenes::double_line();
    check(&s.a, s.line);
    for tracks in [1, 2] {
        let mut s = scenes::straight(tracks, 3000.0, &[(300.0, "A"), (2700.0, "B")]);
        let a = &mut s.a;
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.set_auto_crossovers(true);
        let xo = (tracks == 2).then(|| draw_xo(a, 450.0, 2.0, 520.0, -2.0));
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &s.stations, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        if let Some(xo) = xo {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let packed = a.line_polylines_of(&[line]);
            let rows = &packed[1..1 + packed[0] as usize * LINE_STRIDE];
            assert!(rows.chunks_exact(LINE_STRIDE).any(|r| r[3] == xo as f64 && r[14] >= 0.0));
        }
        check(a, line);
    }
}
