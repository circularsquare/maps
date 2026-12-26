//! T-7575: which lines a state of the rows alone reads while answered edits owe their train work (`take_edited_lines`).

use crate::track::wasm::tests::changed_tests::two_lines;
use crate::track::wasm::TrackApi;

/// While train work is owed, a rows state takes only the lines edits changed, and what that work moved stays noted.
#[test]
fn a_rows_take_leaves_the_lines_train_work_moved() {
    let (mut a, big, small) = two_lines();
    a.set_cash(1e9);
    a.set_now(10.0 * 3600.0);
    let (stops, stop2) = (a.line_stops(big), a.line_stops(small)[1]);
    // a line on big's track, whose trains big's stops move
    let mate = a.new_line_id();
    assert_eq!(a.set_line_with_trains(mate, &stops, 5, 3, 2, 30.0, 180.0, 0, 0, "Mate".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let click = |a: &mut TrackApi, l: u32, s: u32| {
        assert_eq!(a.toggle_stop(l, s), 0, "{}", a.issues());
        assert!(a.owes());
    };
    a.settle_owed();
    a.take_changed_lines();

    // the click before: its train work is done, not read
    click(&mut a, big, stops[1]);
    assert_eq!(a.peek_edited_lines(), vec![big]);
    a.settle_owed();
    assert!(a.peek_noted_lines().contains(&mate), "big's stop moved no train of its mate");
    // the next click takes its own line alone (another edit first, or it would only take the click before back: T-7859)
    assert_eq!(a.set_line_look(big, a.line_name(big), a.line_colour(big) ^ 1), 0, "{}", a.issues());
    click(&mut a, big, stops[1]);
    let got = a.take_edited_lines(&[]);
    assert!(!got.contains(&mate), "{got:?}");
    assert!(a.peek_noted_lines().contains(&mate) && !a.peek_noted_lines().contains(&big) && a.peek_edited_lines().is_empty());

    // taking it back notes the line as an edit does; once nothing is owed, every line is taken
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.peek_edited_lines(), vec![big]);
    a.settle_owed();
    a.take_edited_lines(&[]);
    assert!(a.peek_noted_lines().is_empty() && a.peek_edited_lines().is_empty());

    // two lines clicked before a read are both taken, and one asked for besides
    click(&mut a, big, stops[1]);
    a.settle_owed();
    click(&mut a, small, stop2);
    let got = a.take_edited_lines(&[]);
    assert!(got.contains(&big) && got.contains(&small) && !got.contains(&mate), "{got:?}");
    assert!(a.peek_noted_lines().contains(&mate));
    a.take_edited_lines(&[mate]);
    assert!(!a.peek_noted_lines().contains(&mate), "a line asked for is taken too");
    a.settle_owed();
    a.take_changed_lines();

    // every line noted: all are taken
    click(&mut a, big, stops[1]);
    a.w.svc.note_all();
    assert_eq!(a.peek_edited_lines(), vec![u32::MAX]);
    assert_eq!(a.take_edited_lines(&[]), vec![u32::MAX]);
    assert!(a.peek_noted_lines().is_empty());
}

/// A station placed on a line's track before a stop click on another line: the first line's path names pieces the split
/// took away, so the rows state after both takes it too.
#[test]
fn a_rows_take_reads_a_line_whose_track_was_split() {
    let (mut a, big, small) = two_lines();
    a.set_cash(1e9);
    a.take_changed_lines();
    let e = a.line_path(big)[0] >> 1;
    let pts = a.edge_render(e);
    let k = pts.len() / 6 * 3;
    let (x, y) = (pts[k] as f64, pts[k + 1] as f64);
    assert_eq!(a.add_station(2, e, x, y, 120, "Split".into()), 0, "{}", a.issues());
    let stop = a.line_stops(small)[1];
    assert_eq!(a.toggle_stop(small, stop), 0, "{}", a.issues());
    assert!(a.owes());
    let got = a.take_edited_lines(&[]);
    assert!(got.contains(&big) && got.contains(&small), "{got:?}");
}
