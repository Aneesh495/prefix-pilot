use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// Epoch-based cooperative cancellation token ensuring superseded predictions
/// never reach the editor UI or get attributed in traces.
#[derive(Debug, Clone)]
pub struct CancellationRegistry {
    latest_generation: Arc<AtomicU64>,
    cancelled_count: Arc<AtomicU64>,
}

impl Default for CancellationRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationRegistry {
    pub fn new() -> Self {
        Self {
            latest_generation: Arc::new(AtomicU64::new(0)),
            cancelled_count: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn issue_token(&self, generation_id: u64) -> CancellationToken {
        let prev = self.latest_generation.swap(generation_id, Ordering::SeqCst);
        if prev != 0 && prev < generation_id {
            self.cancelled_count.fetch_add(1, Ordering::Relaxed);
        }
        CancellationToken {
            target_generation: generation_id,
            latest_generation: Arc::clone(&self.latest_generation),
            local_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn mark_superseded(&self, new_generation_id: u64) -> bool {
        let prev = self.latest_generation.swap(new_generation_id, Ordering::SeqCst);
        if prev != 0 && prev != new_generation_id {
            self.cancelled_count.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    pub fn latest_generation(&self) -> u64 {
        self.latest_generation.load(Ordering::SeqCst)
    }

    pub fn cancelled_count(&self) -> u64 {
        self.cancelled_count.load(Ordering::Relaxed)
    }
}

#[derive(Debug, Clone)]
pub struct CancellationToken {
    pub target_generation: u64,
    latest_generation: Arc<AtomicU64>,
    pub local_flag: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn is_cancelled(&self) -> bool {
        if self.local_flag.load(Ordering::Acquire) {
            return true;
        }
        if self.latest_generation.load(Ordering::SeqCst) != self.target_generation {
            self.local_flag.store(true, Ordering::Release);
            return true;
        }
        false
    }

    pub fn cancel_now(&self) {
        self.local_flag.store(true, Ordering::Release);
    }
}
