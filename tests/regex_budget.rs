//! `Regex::with_budget`: a regular expression is compiled within a byte budget that counts what
//! the compile allocates, the pattern text, the parser's representation, the instructions and the
//! DFA (its states with their transition tables and instruction lists, its construction cache and
//! scratch sets), and is refused with `Error::BudgetExceeded` naming the stage at which the budget
//! ran out. A counting global allocator checks that the bytes the compile allocates never exceed
//! what the budget charged, and that `Regex::memory_bytes` covers what the compiled regex keeps.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, PoisonError};

use tantivy_fst::regex::{BudgetStage, Error};
use tantivy_fst::{Automaton, Regex};

struct Counting;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        track(layout.size() as isize);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        track(-(layout.size() as isize));
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // A reallocation holds both blocks at its peak.
        track(new_size as isize);
        let p = System.realloc(ptr, layout, new_size);
        track(-(layout.size() as isize));
        p
    }
}

fn track(delta: isize) {
    let _ = LIVE.try_with(|live| {
        let now = live.get() + delta;
        live.set(now);
        let _ = PEAK.try_with(|peak| {
            if now > peak.get() {
                peak.set(now)
            }
        });
    });
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The tests measure per thread; they also run one at a time so the harness allocates nothing
/// on the measured thread meanwhile.
static SERIAL: Mutex<()> = Mutex::new(());

/// Compiles `re` under `budget` and returns the result, the peak bytes the compile held above
/// what was live before it, and the bytes still live after it.
fn measured(re: &str, budget: usize) -> (Result<Regex, Error>, usize, usize) {
    let base = LIVE.with(Cell::get);
    PEAK.with(|p| p.set(base));
    let result = Regex::with_budget(re, budget);
    let peak = PEAK.with(Cell::get) - base;
    let after = LIVE.with(Cell::get) - base;
    (result, peak.max(0) as usize, after.max(0) as usize)
}

const BIG: usize = 64 << 20;

/// Patterns over every stage: literals, classes (Unicode ones included), case folding,
/// alternations and counted repetitions.
const CORPUS: &[&str] = &[
    "abc",
    "a.*b",
    ".*timeout.*",
    "[a-z]+[0-9]{2,4}",
    "(?i)hello world",
    r"\w+",
    r"\pL",
    r"[^\p{L}]",
    r"\p{Greek}+\d",
    r"(?i)\pL",
    "(foo|bar|baz|qux)+",
    "a{0,40}",
    "[[:alpha:]][[:digit:]]",
    "x{10,20}y{5}",
];

/// For every pattern of the corpus, the compile never holds more bytes than the budget charged,
/// and the compiled regex holds no more than `memory_bytes` reports.
#[test]
fn the_budget_covers_every_byte_the_compile_holds() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for re in CORPUS {
        let (result, peak, after) = measured(re, BIG);
        let regex = result.unwrap_or_else(|e| panic!("{re}: {e}"));
        let charged = regex.peak_charged_bytes();
        assert!(peak <= charged, "{re}: the compile held {peak} bytes, the budget charged {charged}");
        assert!(after <= regex.memory_bytes(), "{re}: the regex keeps {after} bytes, reports {}", regex.memory_bytes());
        assert!(regex.memory_bytes() <= charged, "{re}");
    }
}

/// Matching is unchanged: a budgeted regex accepts exactly what `Regex::new` accepts.
#[test]
fn a_budgeted_regex_matches_as_the_unbudgeted_one() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for re in CORPUS {
        let a = Regex::new(re).unwrap();
        let b = Regex::with_budget(re, BIG).unwrap();
        for input in ["abc", "a12b", "xtimeoutx", "foobar", "Hello World", "αβγ1", "x".repeat(15).as_str(), "", "zz99"] {
            let run = |r: &Regex| {
                let mut s = r.start();
                for byte in input.bytes() {
                    s = r.accept(&s, byte);
                }
                r.is_match(&s)
            };
            assert_eq!(run(&a), run(&b), "{re} on {input:?}");
        }
    }
}

/// A small budget runs out at the stage the pattern's weight lies in: a long pattern with
/// Unicode classes while it is parsed (no instruction compiled), a counted repetition while
/// its instructions are compiled, and a pattern with many DFA states (2^9 states of 4 KiB) while the DFA is built.
#[test]
fn a_budget_runs_out_at_each_stage() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let classes = r"\pL".repeat(200);
    let parse = Regex::with_budget(&classes, 64 << 10).unwrap_err();
    assert!(matches!(parse, Error::BudgetExceeded { stage: BudgetStage::Parse, .. }), "{parse}");

    let program = Regex::with_budget("[a-z]{20000}", 256 << 10).unwrap_err();
    assert!(matches!(program, Error::BudgetExceeded { stage: BudgetStage::Program, .. }), "{program}");

    let dfa = Regex::with_budget("[ab]*a[ab]{8}", 1 << 20).unwrap_err();
    assert!(matches!(dfa, Error::BudgetExceeded { stage: BudgetStage::Dfa, .. }), "{dfa}");
}

/// A refused compile releases everything it allocated, and allocates no more than the budget
/// on its way to the refusal.
#[test]
fn a_refused_compile_stays_within_its_budget_and_frees_everything() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for (re, budget) in [(r"\pL".repeat(200), 64usize << 10), ("[a-z]{20000}".to_string(), 256 << 10), ("[ab]*a[ab]{8}".to_string(), 1 << 20)] {
        let (result, peak, after) = measured(&re, budget);
        assert!(result.is_err(), "{re}");
        drop(result);
        assert!(peak <= budget, "{re}: held {peak} bytes under a budget of {budget}");
        assert!(after <= 1024, "{re}: {after} bytes left after the refusal (its error only)");
    }
}

/// The budget's error names the budget, and `Regex::new` keeps its own limits.
#[test]
fn the_unbudgeted_constructor_is_unchanged() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let e = Regex::with_budget(r"\w+", 1 << 10).unwrap_err();
    assert!(e.to_string().contains("1024"), "{e}");
    assert!(Regex::new(r"\w+").is_ok());
}

/// Patterns whose parse cost is mostly the parser's fixed cost: the empty pattern, empty groups
/// and alternations, single literals, repetitions and flags.
const TRIVIAL: &[&str] = &[
    "", "a", "ab", "|", "||", "a|", "a|b", "()", "(|)", "(?:)", "(?:a|)", "((()))", "a*", "a?",
    "x{2}", "a{0,1}", "(?i)", "(?i)a", "(?s)", ".", r"\d", "[a]", "a(b)c",
];

/// Even the empty pattern is charged what its parse allocates before the parser runs, so a
/// budget below the parser's fixed cost is refused at the parse stage.
#[test]
fn the_empty_pattern_is_charged_for_its_parse() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let e = Regex::with_budget("", 1).unwrap_err();
    assert!(
        matches!(
            e,
            Error::BudgetExceeded {
                budget: 1,
                stage: BudgetStage::Parse
            }
        ),
        "{e:?}"
    );
}

/// The smallest budget that gets a pattern past the parse stage is what admission charges for
/// it; under exactly that budget the parse never holds more than was charged.
#[test]
fn parsing_holds_no_more_than_admission_charged() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for re in TRIVIAL {
        let refused_at_parse = |budget: usize| {
            matches!(
                Regex::with_budget(re, budget),
                Err(Error::BudgetExceeded {
                    stage: BudgetStage::Parse,
                    ..
                })
            )
        };
        // The least budget not refused at the parse stage.
        let (mut low, mut high) = (0usize, BIG);
        while low < high {
            let mid = low + (high - low) / 2;
            if refused_at_parse(mid) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let admitted = low;
        let (result, peak, _) = measured(re, admitted);
        drop(result);
        assert!(
            peak <= admitted,
            "{re:?}: parsing held {peak} bytes, admission charged {admitted}"
        );
    }
}
