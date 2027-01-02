use super::*;

impl DestSearch<'_> {
    /// T-2652: the search just made towards `dst` against the same search with no leaf stations:
    /// costs, next nodes, accepted departures, offers and change nodes to the bit, the settle order
    /// the same nodes with every node after its next.
    pub(super) fn check_plain(&mut self, dst: usize) {
        if self.q.leaves.is_empty() || !(CHECK_PLAIN.with(|c| c.get()) || std::env::var_os("TW_T2652_CHECK").is_some()) {
            return;
        }
        let (g, p) = (self.q.g, self.q.p);
        let leaves = self.q.leaves.len();
        let b = self.plain.get_or_insert_with(|| {
            eprintln!("T-2652 check: {} stations, {leaves} leaves", g.n_st);
            let was = PLAIN_SEARCH.with(|c| c.replace(true));
            let b = Box::new(Search::new(g, p));
            PLAIN_SEARCH.with(|c| c.set(was));
            b
        });
        b.run(dst);
        let a = &self.q;
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let sorted = |x: &[u32]| {
            let mut v = x.to_vec();
            v.sort_unstable();
            v
        };
        assert_eq!(bits(&a.dist), bits(&b.dist), "T-2652: costs towards {dst}");
        assert_eq!(a.next, b.next, "T-2652: next nodes towards {dst}");
        assert_eq!(a.board, b.board, "T-2652: accepted departures towards {dst}");
        assert_eq!(bits(&a.offer), bits(&b.offer), "T-2652: offers towards {dst}");
        assert_eq!(sorted(&a.order), sorted(&b.order), "T-2652: settled nodes towards {dst}");
        let cn = |q: &Search| q.cn.iter().map(|c| (c.st, c.line, c.ban, c.back, c.even, c.cut.to_bits(), c.n, c.dist.to_bits(), c.done, c.feed, c.bits)).collect::<Vec<_>>();
        assert_eq!(cn(a), cn(b), "T-2652: change nodes towards {dst}");
        assert_eq!((&a.cn_bits, &a.cn_feed), (&b.cn_bits, &b.cn_feed), "T-2652: change nodes' departures towards {dst}");
        assert_eq!(a.share, b.share, "T-2652: departures' shares towards {dst}");
        let mut at = vec![usize::MAX; a.n + a.cn.len()];
        for (k, &v) in a.order.iter().enumerate() {
            at[v as usize] = k;
        }
        for &v in &a.order[1..] {
            let v = v as usize;
            if v >= a.s && v < a.n {
                assert!(at[a.next[v] as usize] < at[v], "T-2652: node {v} settled before its next towards {dst}");
            }
            // T-4041: a station or change node after its departures, late lines too, as `enter` lists them: where staying
            // aboard costs extra and those aboard leave, who boards needs only the next stop
            if v < a.s || v >= a.n {
                let (st, on): (usize, Box<dyn Fn(usize, usize) -> bool>) = if v < a.s {
                    (v, Box::new(|_, r: usize| a.board[r >> 6] >> (r & 63) & 1 == 1))
                } else {
                    let b0 = a.cn[v - a.n].bits as usize;
                    (a.cn[v - a.n].st as usize, Box::new(move |i: usize, _| a.cn_bits[b0 + i / 64] >> (i % 64) & 1 == 1))
                };
                let e0 = g.adj_off[st] as usize;
                for e in e0..g.adj_off[st + 1] as usize {
                    let r = g.adj_to[e] as usize - a.s;
                    if on(e - e0, r) {
                        let rides = (a.s..a.n).contains(&(a.next[a.s + r] as usize));
                        if a.rn[r].stay == 0.0 || rides {
                            assert!(at[a.s + r] < at[v], "T-4041: node {v} settled before its departure {r} towards {dst}");
                        }
                        if !rides {
                            assert!(at[g.rn_next[r] as usize] < at[v], "M211: node {v} settled before the stop after its departure {r} towards {dst}");
                        }
                    }
                }
            }
        }
    }
}
