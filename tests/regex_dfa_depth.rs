//! The DFA's epsilon closure follows chains of jumps and splits as long as the program; it walks
//! them on a budgeted heap stack, so a deep chain is built or refused with an error but never
//! overflows the thread's stack (which would abort the host).

use tantivy_fst::regex::{BudgetStage, Error};
use tantivy_fst::{Automaton, Regex};

/// A stack far smaller than a deep chain needs when walked recursively.
const SMALL_STACK: usize = 256 << 10;

fn on_small_stack<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(SMALL_STACK)
        .spawn(work)
        .unwrap()
        .join()
        .unwrap()
}

/// `ab|ab|...|ab|c` with 20,000 `ab`: the alternatives share no common prefix (`c`), so the
/// alternation is compiled as written and the start state's closure is a chain of 20,000 splits,
/// while the DFA has only a handful of states.
fn deep_alternation() -> String {
    let mut pattern = "ab|".repeat(20_000);
    pattern.push('c');
    pattern
}

fn matches(regex: &Regex, input: &str) -> bool {
    let mut state = regex.start();
    for byte in input.bytes() {
        state = regex.accept(&state, byte);
    }
    regex.is_match(&state)
}

/// A deep chain of splits compiles on a small stack, unbudgeted and budgeted, and matches as
/// written.
#[test]
fn a_deep_chain_of_splits_compiles_without_overflowing() {
    let unbudgeted = on_small_stack(|| Regex::new(&deep_alternation()).unwrap());
    let budgeted = on_small_stack(|| Regex::with_budget(&deep_alternation(), 256 << 20).unwrap());
    for regex in [&unbudgeted, &budgeted] {
        assert!(matches(regex, "ab"));
        assert!(matches(regex, "c"));
        assert!(!matches(regex, "a"));
        assert!(!matches(regex, "abab"));
    }
}

/// From the least budget that gets the pattern past its program to one that builds it, every
/// budget either builds the DFA or refuses it at the DFA stage, on a small stack.
#[test]
fn a_deep_chain_of_splits_is_built_or_refused_under_any_budget() {
    let past_program = |budget: usize| {
        !matches!(
            Regex::with_budget(&deep_alternation(), budget),
            Err(Error::BudgetExceeded {
                stage: BudgetStage::Parse | BudgetStage::Program,
                ..
            })
        )
    };
    let (mut low, mut high) = (0usize, 256 << 20);
    while low < high {
        let mid = low + (high - low) / 2;
        if past_program(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    let mut budget = low;
    loop {
        let result =
            *on_small_stack(move || Box::new(Regex::with_budget(&deep_alternation(), budget)));
        match result.map(|_| ()) {
            Ok(()) => break,
            Err(Error::BudgetExceeded {
                stage: BudgetStage::Dfa,
                ..
            }) => {}
            Err(e) => panic!("budget {budget}: {e:?}"),
        }
        budget += budget / 64 + 1;
    }
}
