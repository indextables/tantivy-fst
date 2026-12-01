use std::collections::{HashMap, HashSet};
use std::fmt;

use super::sparse::SparseSet;
use super::Budget;
use super::Error;
use super::Inst;
use std::mem::size_of;

/// The bytes a std `HashMap`/`HashSet` table with room for `capacity` entries of `entry` bytes
/// allocates: buckets are a power of two holding the capacity at a load factor of 7/8, each with
/// one control byte, plus one SIMD group of control bytes; a quarter is added as a margin.
fn table_bytes(capacity: usize, entry: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    let buckets = (capacity.saturating_mul(8) / 7).max(4).next_power_of_two();
    let bytes = buckets.saturating_mul(entry + 1).saturating_add(16);
    bytes.saturating_add(bytes / 4)
}

const STATE_LIMIT: usize = 1_000; // currently at least 2MB >_<

pub struct DfaBuilder<'a> {
    dfa: Dfa,
    cache: HashMap<Vec<usize>, usize>,
    budget: &'a mut Budget,
    /// Charged for the construction only: the cache's table and keys, the scratch sets, the
    /// work stack and the seen set; released when the build ends.
    transient: usize,
    cache_table: usize,
    /// The epsilon closure's work stack, kept for reuse across closures; its capacity is charged
    /// as `stack_charged` before it grows and released when the build ends.
    stack: Vec<usize>,
    stack_charged: usize,
}

pub struct Dfa {
    insts: Vec<Inst>,
    states: Vec<State>,
}

struct State {
    insts: Vec<usize>,
    next: [Option<usize>; 256],
    is_match: bool,
}

impl<'a> DfaBuilder<'a> {
    /// Takes the compiled instructions, already charged to `budget` by the compiler.
    pub fn new(insts: Vec<Inst>, budget: &'a mut Budget) -> Result<Self, Error> {
        let states = 16 * size_of::<State>();
        let cache_table = table_bytes(1024, size_of::<(Vec<usize>, usize)>());
        budget.charge(states)?;
        budget.charge(cache_table)?;
        Ok(DfaBuilder {
            dfa: Dfa {
                insts,
                states: Vec::with_capacity(16),
            },
            cache: HashMap::with_capacity(1024),
            budget,
            transient: 0,
            cache_table,
            stack: Vec::new(),
            stack_charged: 0,
        })
    }

    pub fn build(mut self) -> Result<Dfa, Error> {
        let built = self.build_states();
        // The cache, the scratch sets, the stacks and the seen set are freed with the builder.
        self.budget
            .release(self.transient + self.cache_table + self.stack_charged);
        built?;
        let dfa = std::mem::replace(&mut self.dfa, Dfa { insts: Vec::new(), states: Vec::new() });
        Ok(dfa)
    }

    fn charge_transient(&mut self, bytes: usize) -> Result<(), Error> {
        self.budget.charge(bytes)?;
        self.transient += bytes;
        Ok(())
    }

    fn build_states(&mut self) -> Result<(), Error> {
        let n = self.dfa.insts.len();
        self.charge_transient(4 * n * size_of::<usize>())?;
        let mut cur = SparseSet::new(n);
        let mut next = SparseSet::new(n);

        self.add(&mut cur, 0)?;
        let first = match self.cached_state(&cur)? {
            Some(first) => first,
            None => return Ok(()),
        };
        // The work stack and the seen set grow with the states: each holds at most one entry
        // per state, so they are sized for the state limit up front.
        self.charge_transient((STATE_LIMIT + 1) * size_of::<usize>())?;
        self.charge_transient(table_bytes(STATE_LIMIT + 1, size_of::<usize>()))?;
        let mut states: Vec<usize> = Vec::with_capacity(STATE_LIMIT + 1);
        states.push(first);
        let mut seen: HashSet<usize> = HashSet::with_capacity(STATE_LIMIT + 1);
        while let Some(s) = states.pop() {
            for b in 0..256 {
                let ns = self.run_state(&mut cur, &mut next, s, b as u8)?;
                if self.dfa.states.len() > STATE_LIMIT {
                    return Err(Error::TooManyStates(STATE_LIMIT));
                }
                if let Some(ns) = ns {
                    if !seen.contains(&ns) {
                        seen.insert(ns);
                        states.push(ns);
                    }
                }
            }
        }
        Ok(())
    }

    fn run_state(
        &mut self,
        cur: &mut SparseSet,
        next: &mut SparseSet,
        state: usize,
        byte: u8,
    ) -> Result<Option<usize>, Error> {
        cur.clear();
        for &ip in &self.dfa.states[state].insts {
            cur.add(ip);
        }
        self.run(cur, next, byte)?;
        let next_state = self.cached_state(next)?;
        self.dfa.states[state].next[byte as usize] = next_state;
        Ok(next_state)
    }

    /// Adds `ip` and every instruction reachable from it through jumps and splits to `set`, in
    /// the order a depth-first walk reaches them (a split's first branch's closure before its
    /// second's). The walk runs on a heap stack charged to the budget, never on the thread's
    /// stack, since a chain of jumps and splits is as deep as the program. The stack holds at
    /// most one entry per instruction plus one: each instruction is added once, and adding one
    /// replaces its entry with at most two.
    fn add(&mut self, set: &mut SparseSet, ip: usize) -> Result<(), Error> {
        use super::Inst::*;

        self.push(ip)?;
        while let Some(ip) = self.stack.pop() {
            if set.contains(ip) {
                continue;
            }
            set.add(ip);
            match self.dfa.insts[ip] {
                Match | Range(_, _) => {}
                Jump(target) => self.push(target)?,
                Split(first, second) => {
                    // Popped in reverse: the first branch is walked first.
                    self.push(second)?;
                    self.push(first)?;
                }
            }
        }
        Ok(())
    }

    /// Pushes `ip` on the closure's work stack, charging its growth before it happens.
    fn push(&mut self, ip: usize) -> Result<(), Error> {
        if self.stack.len() == self.stack.capacity() {
            if let Err(e) = self.reserve_stack() {
                self.stack.clear();
                return Err(e);
            }
        }
        self.stack.push(ip);
        Ok(())
    }

    /// Grows the closure's work stack, charging the growth before it happens and releasing the
    /// old block after.
    fn reserve_stack(&mut self) -> Result<(), Error> {
        let old = self.stack.capacity();
        let new = (old * 2).max(16);
        self.budget.charge(new * size_of::<usize>())?;
        self.stack.reserve_exact(new - self.stack.len());
        self.budget.release(old * size_of::<usize>());
        self.stack_charged = new * size_of::<usize>();
        let extra = self.stack.capacity() - new;
        if extra > 0 {
            self.budget.charge(extra * size_of::<usize>())?;
            self.stack_charged += extra * size_of::<usize>();
        }
        Ok(())
    }

    /// Sets `to` to the closure of the instructions `from` reaches on `byte`.
    fn run(&mut self, from: &SparseSet, to: &mut SparseSet, byte: u8) -> Result<(), Error> {
        use super::Inst::*;
        to.clear();
        for i in 0..from.len() {
            let ip = from.get(i);
            if let Range(s, e) = self.dfa.insts[ip] {
                if s <= byte && byte <= e {
                    self.add(to, ip + 1)?;
                }
            }
        }
        Ok(())
    }

    /// Grows the states vector, charging the growth before it happens.
    fn reserve_state(&mut self) -> Result<(), Error> {
        let states = &self.dfa.states;
        if states.len() < states.capacity() {
            return Ok(());
        }
        let old = states.capacity();
        let new = (old * 2).max(4);
        self.budget.charge(new * size_of::<State>())?;
        self.dfa.states.reserve_exact(new - old);
        let extra = self.dfa.states.capacity() - new;
        if extra > 0 {
            self.budget.charge(extra * size_of::<State>())?;
        }
        self.budget.release(old * size_of::<State>());
        Ok(())
    }

    /// Grows the cache's table, charging the growth before it happens.
    fn reserve_cache(&mut self) -> Result<(), Error> {
        if self.cache.len() < self.cache.capacity() {
            return Ok(());
        }
        let entry = size_of::<(Vec<usize>, usize)>();
        let target = self.cache.len().max(1) * 2;
        let grown = table_bytes(target, entry);
        self.budget.charge(grown)?;
        self.cache.reserve(target - self.cache.len());
        self.budget.release(self.cache_table);
        self.cache_table = grown;
        Ok(())
    }

    fn cached_state(&mut self, set: &SparseSet) -> Result<Option<usize>, Error> {
        use super::Inst::*;
        use std::collections::hash_map::Entry;

        // There are probably many ways to optimize this routine. ---AG

        let kept = (0..set.len()).filter(|&i| !matches!(self.dfa.insts[set.get(i)], Jump(_) | Split(_, _))).count();
        if kept == 0 {
            return Ok(None);
        }
        // The state's instruction list and the cache key copied from it.
        let list = kept * size_of::<usize>();
        self.budget.charge(2 * list)?;
        let mut insts = Vec::with_capacity(kept);
        let mut is_match = false;
        for i in 0..set.len() {
            let ip = set.get(i);
            match self.dfa.insts[ip] {
                Jump(_) | Split(_, _) => {}
                Range(_, _) => insts.push(ip),
                Match => {
                    is_match = true;
                    insts.push(ip);
                }
            }
        }
        if let Some(&si) = self.cache.get(&insts) {
            self.budget.release(2 * list);
            return Ok(Some(si));
        }
        self.reserve_state()?;
        self.reserve_cache()?;
        // The key stays with the cache until the build ends; the list stays with the state.
        self.transient += list;
        let key = insts.clone();
        self.dfa.states.push(State {
            insts,
            next: [None; 256],
            is_match,
        });
        let si = self.dfa.states.len() - 1;
        match self.cache.entry(key) {
            Entry::Vacant(v) => {
                v.insert(si);
            }
            Entry::Occupied(_) => unreachable!("checked absent above"),
        }
        Ok(Some(si))
    }
}

impl Dfa {
    /// The heap bytes the DFA keeps: its instructions, its states and their instruction lists.
    pub fn memory_bytes(&self) -> usize {
        self.insts.capacity() * size_of::<Inst>()
            + self.states.capacity() * size_of::<State>()
            + self.states.iter().map(|s| s.insts.capacity() * size_of::<usize>()).sum::<usize>()
    }

    pub fn is_match(&self, si: usize) -> bool {
        self.states[si].is_match
    }

    pub fn accept(&self, si: usize, byte: u8) -> Option<usize> {
        self.states[si].next[byte as usize]
    }
}

impl fmt::Debug for Dfa {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for (i, inst) in self.insts.iter().enumerate() {
            writeln!(f, "{:03} {:?}", i, inst)?;
        }
        writeln!(f, "------------")?;
        for (i, state) in self.states.iter().enumerate() {
            if state.is_match {
                writeln!(f, "{:03}* {:?}", i, state.insts)?;
            } else {
                writeln!(f, "{:03}  {:?}", i, state.insts)?;
            }
            for j in 0..256 {
                if let Some(si) = state.next[j] {
                    writeln!(f, "{:03}   {:X} => {}", i, j, si)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Budget, BudgetStage, Error, Inst};
    use super::{DfaBuilder, SparseSet};

    /// The recursive walk the closure replaces, as the reference for its order.
    fn recursive_add(insts: &[Inst], set: &mut SparseSet, ip: usize) {
        if set.contains(ip) {
            return;
        }
        set.add(ip);
        match insts[ip] {
            Inst::Match | Inst::Range(_, _) => {}
            Inst::Jump(target) => recursive_add(insts, set, target),
            Inst::Split(first, second) => {
                recursive_add(insts, set, first);
                recursive_add(insts, set, second);
            }
        }
    }

    /// A program of `n` instructions whose jumps and splits point anywhere, from a small
    /// deterministic generator.
    fn program(n: usize, seed: u64) -> Vec<Inst> {
        let mut state = seed;
        let mut next = move |bound: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % bound
        };
        (0..n)
            .map(|_| match next(4) {
                0 => Inst::Match,
                1 => Inst::Range(b'a', b'a'),
                2 => Inst::Jump(next(n)),
                _ => Inst::Split(next(n), next(n)),
            })
            .collect()
    }

    fn order(set: &SparseSet) -> Vec<usize> {
        (0..set.len()).map(|i| set.get(i)).collect()
    }

    /// The closure adds instructions in the order the recursive walk did: a split's first
    /// branch's closure before its second's.
    #[test]
    fn the_closure_keeps_the_recursive_order() {
        for seed in 0..200 {
            let n = 1 + (seed as usize % 40);
            let insts = program(n, seed);
            let mut expected = SparseSet::new(n);
            let mut budget = Budget::new(usize::MAX);
            let mut builder = DfaBuilder::new(program(n, seed), &mut budget).unwrap();
            for start in 0..n {
                expected.clear();
                recursive_add(&insts, &mut expected, start);
                let mut actual = SparseSet::new(n);
                builder.add(&mut actual, start).unwrap();
                assert_eq!(
                    order(&actual),
                    order(&expected),
                    "seed {seed}, start {start}"
                );
            }
        }
    }

    /// The closure's work stack is charged before it grows: a budget with room for less than a
    /// deep chain's stack refuses the walk at the DFA stage.
    #[test]
    fn the_closure_stack_is_charged_to_the_budget() {
        // ip i < k splits into i + 1 and the range k + 1 + i, so the walk holds k ranges pending.
        let k = 10_000;
        let mut insts: Vec<Inst> = (0..k).map(|i| Inst::Split(i + 1, k + 1 + i)).collect();
        insts.push(Inst::Match);
        insts.extend((0..k).map(|_| Inst::Range(b'a', b'a')));
        insts.push(Inst::Match);
        let n = insts.len();

        let mut budget = Budget::new(usize::MAX);
        budget.stage = BudgetStage::Dfa;
        let mut builder = DfaBuilder::new(insts, &mut budget).unwrap();
        // Room for a stack of a thousand entries, not ten thousand.
        builder.budget.limit = builder.budget.used + 1_000 * std::mem::size_of::<usize>();
        let mut set = SparseSet::new(n);
        let refused = builder.add(&mut set, 0).unwrap_err();
        assert!(
            matches!(
                refused,
                Error::BudgetExceeded {
                    stage: BudgetStage::Dfa,
                    ..
                }
            ),
            "{refused:?}"
        );
        assert!(builder.budget.used <= builder.budget.limit);

        builder.budget.limit = usize::MAX;
        let mut set = SparseSet::new(n);
        builder.add(&mut set, 0).unwrap();
        assert_eq!(set.len(), n - 1);
        assert!(builder.stack_charged >= k * std::mem::size_of::<usize>());
    }
}
