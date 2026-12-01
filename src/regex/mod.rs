use crate::Automaton;
use regex_syntax;
use std::fmt;

mod compile;
mod dfa;
mod error;
mod sparse;

pub use self::error::{BudgetStage, Error};

/// A regular expression for searching FSTs with Unicode support.
///
/// Regular expressions are compiled down to a deterministic finite automaton
/// that can efficiently search any finite state transducer. Notably, most
/// regular expressions only need to explore a small portion of a finite state
/// transducer without loading all of it into memory.
///
/// # Syntax
///
/// `Regex` supports fully featured regular expressions. Namely, it supports
/// all of the same constructs as the standard `regex` crate except for the
/// following things:
///
/// 1. Lazy quantifiers, since a regular expression automaton only reports
///    whether a key matches at all, and not its location. Namely, lazy
///    quantifiers such as `+?` only modify the location of a match, but never
///    change a non-match into a match or a match into a non-match.
/// 2. Word boundaries (i.e., `\b`). Because such things are hard to do in
///    a deterministic finite automaton, but not impossible. As such, these
///    may be allowed some day.
/// 3. Other zero width assertions like `^` and `$`. These are easier to
///    support than word boundaries, but are still tricky and usually aren't
///    as useful when searching dictionaries.
///
/// Otherwise, the [full syntax of the `regex`
/// crate](http://doc.rust-lang.org/regex/regex/index.html#syntax)
/// is supported. This includes all Unicode support and relevant flags.
/// (The `U` and `m` flags are no-ops because of (1) and (3) above,
/// respectively.)
///
/// # Matching semantics
///
/// A regular expression matches a key in a finite state transducer if and only
/// if it matches from the start of a key all the way to end. Stated
/// differently, every regular expression `(re)` is matched as if it were
/// `^(re)$`. This means that if you want to do a substring match, then you
/// must use `.*substring.*`.
///
/// **Caution**: Starting a regular expression with `.*` means that it could
/// potentially match *any* key in a finite state transducer. This implies that
/// all keys could be visited, which could be slow. It is possible that this
/// crate will grow facilities for detecting regular expressions that will
/// scan a large portion of a transducer and optionally disallow them.
///
pub struct Regex {
    original: String,
    dfa: dfa::Dfa,
    memory_bytes: usize,
    peak_charged_bytes: usize,
}

/// The heap bytes one parsed pattern byte can cost while it is parsed (the syntax tree and the
/// high-level IR together), with a margin of two over the most measured for regex-syntax 0.8
/// (case-folded literals, about 470 bytes).
const PARSE_BYTES_PER_PATTERN_BYTE: usize = 1 << 10;
/// The heap bytes one class (a Unicode class escape, a bracketed class or `.`) can cost while
/// it is parsed, with a margin of two over the most measured for regex-syntax 0.8 (`(?i)\pL`,
/// about 73 KiB).
const PARSE_BYTES_PER_CLASS: usize = 160 << 10;
/// The heap bytes any parse can cost beyond its per-byte and per-class bounds (the parser's
/// boxed spans and stacks, the root of the syntax tree), charged for every pattern, the empty one
/// included, with a margin of two over the most measured for regex-syntax 0.8.12: the empty
/// pattern allocates 320 bytes, and the patterns of up to four bytes over `a|()*?+{}[]^$.\-:,0`
/// at most 1,176 bytes over the per-byte bound (a lone `|`, which allocates 2,200).
const PARSE_BYTES_PER_PARSE: usize = 5 << 9;
/// The instruction limit `Regex::new` applies.
const DEFAULT_SIZE_LIMIT: usize = 10 * (1 << 20);

/// A byte budget a compile charges before each allocation it makes and releases as it frees
/// them; `peak` is the most it held charged at once.
pub(crate) struct Budget {
    limit: usize,
    used: usize,
    peak: usize,
    stage: BudgetStage,
}

impl Budget {
    fn new(limit: usize) -> Budget {
        Budget { limit, used: 0, peak: 0, stage: BudgetStage::Parse }
    }

    pub(crate) fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        let used = self
            .used
            .checked_add(bytes)
            .filter(|used| *used <= self.limit)
            .ok_or(Error::BudgetExceeded { budget: self.limit, stage: self.stage })?;
        self.used = used;
        self.peak = self.peak.max(used);
        Ok(())
    }

    pub(crate) fn release(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }
}

/// An upper bound of what parsing `re` allocates, derived from the pattern before parsing; never
/// less than the parser's fixed cost, so no pattern is admitted to the parser for free.
fn parse_bound(re: &str) -> usize {
    let classes = re.bytes().filter(|b| matches!(b, b'\\' | b'[' | b'.')).count();
    re.len()
        .saturating_mul(PARSE_BYTES_PER_PATTERN_BYTE)
        .saturating_add(classes.saturating_mul(PARSE_BYTES_PER_CLASS))
        .saturating_add(PARSE_BYTES_PER_PARSE)
}

#[derive(Eq, PartialEq)]
pub(crate) enum Inst {
    Match,
    Jump(usize),
    Split(usize, usize),
    Range(u8, u8),
}

impl Regex {
    /// Create a new regular expression query.
    ///
    /// The query finds all terms matching the regular expression.
    ///
    /// If the regular expression is malformed or if it results in an automaton
    /// that is too big, then an error is returned.
    ///
    /// A `Regex` value satisfies the `Automaton` trait, which means it can be
    /// used with the `search` method of any finite state transducer.
    #[inline]
    pub fn new(re: &str) -> Result<Regex, Error> {
        Regex::compile(DEFAULT_SIZE_LIMIT, re, &mut Budget::new(usize::MAX))
    }

    /// Compiles `re` as [`Regex::new`] does, within a budget of `budget_bytes`: every byte the
    /// compile allocates is charged before it is allocated (the pattern text, the parser's
    /// representation as a bound derived from the pattern, the instructions, the DFA's states
    /// with their transition tables and instruction lists, its construction cache, scratch sets
    /// and the work stack of its epsilon closures) and released when freed. A compile the budget cannot cover fails with
    /// [`Error::BudgetExceeded`] naming the stage, having held no more than the budget.
    pub fn with_budget(re: &str, budget_bytes: usize) -> Result<Regex, Error> {
        Regex::compile(DEFAULT_SIZE_LIMIT, re, &mut Budget::new(budget_bytes))
    }

    /// The heap bytes the compiled regex keeps: its pattern text, instructions and DFA.
    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// The most bytes the compile held charged at once.
    pub fn peak_charged_bytes(&self) -> usize {
        self.peak_charged_bytes
    }

    fn compile(size: usize, re: &str, budget: &mut Budget) -> Result<Regex, Error> {
        budget.stage = BudgetStage::Parse;
        budget.charge(re.len())?;
        let bound = parse_bound(re);
        budget.charge(bound)?;
        let hir = regex_syntax::Parser::new().parse(re)?;
        budget.stage = BudgetStage::Program;
        let insts = self::compile::Compiler::new(size, budget).compile(&hir)?;
        drop(hir);
        budget.release(bound);
        budget.stage = BudgetStage::Dfa;
        let dfa = self::dfa::DfaBuilder::new(insts, budget)?.build()?;
        let original = re.to_owned();
        let memory_bytes = original.capacity() + dfa.memory_bytes();
        Ok(Regex {
            original,
            dfa,
            memory_bytes,
            peak_charged_bytes: budget.peak,
        })
    }
}

impl Automaton for Regex {
    type State = Option<usize>;

    #[inline]
    fn start(&self) -> Option<usize> {
        Some(0)
    }

    #[inline]
    fn is_match(&self, state: &Option<usize>) -> bool {
        state.map(|state| self.dfa.is_match(state)).unwrap_or(false)
    }

    #[inline]
    fn can_match(&self, state: &Option<usize>) -> bool {
        state.is_some()
    }

    #[inline]
    fn accept(&self, state: &Option<usize>, byte: u8) -> Option<usize> {
        state.and_then(|state| self.dfa.accept(state, byte))
    }
}

impl fmt::Debug for Regex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "Regex({:?})", self.original)?;
        self.dfa.fmt(f)
    }
}

impl fmt::Debug for Inst {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        use self::Inst::*;
        match *self {
            Match => write!(f, "Match"),
            Jump(ip) => write!(f, "JUMP {}", ip),
            Split(ip1, ip2) => write!(f, "SPLIT {}, {}", ip1, ip2),
            Range(s, e) => write!(f, "RANGE {:X}-{:X}", s, e),
        }
    }
}
