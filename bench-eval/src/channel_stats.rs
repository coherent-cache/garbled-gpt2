/// Snapshot of channel I/O counters (bytes sent/received).
///
/// The underlying TCP channel implementation in `scuttlebutt` exposes
/// counter methods that we simply read and cache here.  This lets callers
/// record pre-/post-execution snapshots and compute deltas without holding
/// a mutable reference to the channel.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ChannelStats {
    pub bytes_sent: usize,
    pub bytes_received: usize,
}

impl ChannelStats {
    /// Capture current counters from a `TcpChannel` (or any object that offers
    /// the same API).
    pub fn capture<C>(chan: &C) -> Self
    where
        C: HasIoCounters,
    {
        ChannelStats {
            bytes_sent: chan.bytes_sent(),
            bytes_received: chan.bytes_received(),
        }
    }

    /// Compute the delta between two snapshots.
    pub fn delta(&self, other: &ChannelStats) -> ChannelStats {
        ChannelStats {
            bytes_sent: other.bytes_sent.saturating_sub(self.bytes_sent),
            bytes_received: other.bytes_received.saturating_sub(self.bytes_received),
        }
    }
}

/// Simple trait abstraction so we don't directly depend on a concrete channel
/// type in this helper crate.
pub trait HasIoCounters {
    fn bytes_sent(&self) -> usize;
    fn bytes_received(&self) -> usize;
}

// Blanket impl for `scuttlebutt::channel::TrackChannel<C>` which internally
// tracks the number of bits read/written. We convert the floating-point
// kilobyte counters back to byte counts (rounded to nearest).
impl<C> HasIoCounters for scuttlebutt::channel::TrackChannel<C>
where
    C: scuttlebutt::channel::AbstractChannel,
{
    fn bytes_sent(&self) -> usize {
        // kilobytes_written() returns bits/8192. Convert to bytes.
        (self.kilobytes_written() * 1024.0).round() as usize
    }

    fn bytes_received(&self) -> usize {
        (self.kilobytes_read() * 1024.0).round() as usize
    }
}
