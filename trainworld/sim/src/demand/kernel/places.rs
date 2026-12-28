use super::*;
use std::borrow::Cow;

/// The stations a table of station pairs is sized by, never the whole network's (T-8083): those its
/// trips can start or end at, in rising order. The order is part of it: riders are added up over the
/// start stations in it, and another would change the sums' last bits.
#[derive(Clone)]
pub struct Places<'a> {
    pub st: Cow<'a, [u32]>,
    /// each of the network's stations' place in `st`, `NONE` where it has none
    pub at: Cow<'a, [u32]>,
}

impl Places<'static> {
    pub fn of(marked: &[bool]) -> Places<'static> {
        let (mut st, mut at) = (vec![], vec![NONE; marked.len()]);
        for a in (0..marked.len()).filter(|&a| marked[a]) {
            at[a] = st.len() as u32;
            st.push(a as u32);
        }
        Places { st: st.into(), at: at.into() }
    }
    /// All of a network's `n` stations.
    #[cfg(test)]
    pub fn all(n: usize) -> Places<'static> {
        Places::of(&vec![true; n])
    }
}

impl Places<'_> {
    pub fn len(&self) -> usize {
        self.st.len()
    }
    pub fn is_empty(&self) -> bool {
        self.st.is_empty()
    }
    /// Each access entry's station's place.
    pub fn entries(&self, sz: &Subzones) -> Vec<u32> {
        sz.acc_st.iter().map(|&a| self.at[a as usize]).collect()
    }
}
