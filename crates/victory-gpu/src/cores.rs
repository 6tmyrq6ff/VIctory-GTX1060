//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
#[cfg(test)]
fn cpu_sets() -> Vec<(u32, u8)> {
    cpu_sets_cores().into_iter().map(|(id, class, _)| (id, class)).collect()
}

/// [`cpu_sets`], each with the index of its core (two sets of one core are
/// its two hardware threads).
fn cpu_sets_cores() -> Vec<(u32, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.CoreIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (all, own, of) = FAST.get_or_init(|| {
        let cores = cpu_sets_cores();
        let sets: Vec<(u32, u8)> = cores.iter().map(|c| (c.0, c.1)).collect();
        let fast = fast_of(&sets);
        let (others, own) = if submit_core() { own_core(&fast, &cores) } else { (fast.clone(), Vec::new()) };
        (others, own, sets.len())
    });
    // The submitting thread alone on one fast core ([`submit_core`]).
    let fast = if what == "victory-submit" && !own.is_empty() { own } else { all };
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// Whether the submitting thread has a fast core to itself
/// (`VICTORY_SUBMIT_CORE=1`; off by default): it is kept on one hardware
/// thread of the last fast core, and our other threads kept on the fast
/// cores are kept off both of that core's.
fn submit_core() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_CORE").is_some_and(|v| v == "1"))
}

/// Of the `fast` sets: those of all cores but the last (for the others), and
/// one set of the last core (for the thread that has it to itself). Nothing
/// for that thread where there are fewer than three fast cores.
fn own_core(fast: &[u32], cores: &[(u32, u8, u8)]) -> (Vec<u32>, Vec<u32>) {
    let core_of = |id: u32| cores.iter().find(|c| c.0 == id).map(|c| c.2);
    let mut indices: Vec<u8> = fast.iter().filter_map(|&id| core_of(id)).collect();
    indices.sort_unstable();
    indices.dedup();
    let Some(&last) = indices.last().filter(|_| indices.len() >= 3) else {
        return (fast.to_vec(), Vec::new());
    };
    let others = fast.iter().copied().filter(|&id| core_of(id) != Some(last)).collect();
    let own = fast.iter().copied().filter(|&id| core_of(id) == Some(last)).take(1).collect();
    (others, own)
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. Benchmarked on i5-12400F (6C/12T): halves
/// GPU idle time behind the submitting thread (24.7 -> 13.2 ms).
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        // Four fast cores of two hardware threads and two slow ones: the last
        // fast core is left to one thread.
        let cores = [(1, 1, 0), (2, 1, 0), (3, 1, 2), (4, 1, 2), (5, 1, 4), (6, 1, 4), (7, 0, 6), (8, 0, 7)];
        assert_eq!(own_core(&[1, 2, 3, 4, 5, 6], &cores), (vec![1, 2, 3, 4], vec![5]));
        assert_eq!(own_core(&[1, 2, 3, 4], &cores), (vec![1, 2, 3, 4], vec![]));
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }
}
