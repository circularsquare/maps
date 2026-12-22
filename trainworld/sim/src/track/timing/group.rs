//! The key of a group of lines worked out together (`timing::retime`'s and `spaced_pairs`' clusters, the gap pass's
//! components).

use std::sync::Arc;

/// Everything a group's work reads, as bits: what its lines share, read every time, and each line's own (lines ascending),
/// which must depend on nothing `RunSnap::changed_lines` does not compare: an unchanged line's bits are taken from the last key.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupKey {
    shared: Vec<u64>,
    lines: Vec<(u32, Arc<Vec<u64>>)>,
}

impl GroupKey {
    /// `lines`' key now: `words` writes a line's own bits, asked only for the lines `changed` marks and those not in `last`.
    pub(crate) fn read(last: Option<&GroupKey>, changed: &[bool], lines: &[u32], shared: Vec<u64>, words: impl Fn(u32, &mut Vec<u64>)) -> GroupKey {
        let read = |l: u32| {
            let mut out = vec![];
            words(l, &mut out);
            out
        };
        let lines = lines
            .iter()
            .map(|&l| {
                let last = last.filter(|_| !changed[l as usize]);
                let kept = last.and_then(|k| k.lines.binary_search_by_key(&l, |x| x.0).ok().map(|i| k.lines[i].1.clone()));
                #[cfg(test)]
                match &kept {
                    Some(w) => assert!(**w == read(l), "line {l} changed, and the run's comparison (RunSnap) did not see it"),
                    None => crate::track::scans::count("tm.line_keys", 1),
                }
                (l, kept.unwrap_or_else(|| Arc::new(read(l))))
            })
            .collect();
        GroupKey { shared, lines }
    }
}
