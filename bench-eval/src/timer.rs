use std::time::Instant;

/// Simple wall-clock timer helper built on `std::time::Instant`.
#[derive(Debug, Clone)]
pub struct Timer {
    start: Instant,
}

impl Timer {
    /// Start a new timer instance.
    #[inline]
    pub fn start() -> Self {
        Timer {
            start: Instant::now(),
        }
    }

    /// Milliseconds elapsed since the timer was created.
    #[inline]
    pub fn elapsed_ms(&self) -> u128 {
        self.start.elapsed().as_millis()
    }
}
