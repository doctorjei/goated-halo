//! Work shared out between a few threads.

use std::sync::Mutex;

/// Runs `work` on every item, on this thread and up to `threads - 1` others.
/// Each has a scratch value of its own from `scratch`. Results must not depend
/// on the order.
pub fn for_each<T: Send, S>(
    threads: usize,
    items: impl Iterator<Item = T> + Send,
    scratch: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, T) + Sync,
) {
    let items = Mutex::new(items);
    let run = || {
        let mut scratch = scratch();
        // A statement of its own releases the lock before the work.
        let next = || items.lock().ok()?.next();
        while let Some(item) = next() {
            work(&mut scratch, item);
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            // Without another thread the others do its share.
            if std::thread::Builder::new().spawn_scoped(scope, run).is_err() {
                break;
            }
        }
        run();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_item_runs_once() {
        for threads in [0, 1, 3, 8] {
            let mut values = vec![0; 100];
            for_each(threads, values.iter_mut().enumerate(), || 1, |one, (i, v)| *v += i + *one);
            assert!(values.iter().enumerate().all(|(i, &v)| v == i + 1));
        }
    }
}
