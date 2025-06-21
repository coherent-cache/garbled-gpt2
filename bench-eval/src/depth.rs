use anyhow::Result;
use fancy_garbling::depth_informer::DepthInformer;
use fancy_garbling::{Fancy, FancyArithmetic};

/// Execute a closure using `DepthInformer` and return (multiplicative_depth, rows).
///
/// The closure should build its circuit using the provided `DepthInformer` instance.
/// Any error propagated from the closure will be returned to the caller.
pub fn measure_depth_rows<F>(build: F) -> Result<(usize, usize)>
where
    F: FnOnce(&mut DepthInformer) -> Result<()>,
{
    let mut di = DepthInformer::new();
    build(&mut di)?;
    // Unfortunately `DepthInformer` does not expose accessor methods, but its
    // `Display` impl prints nicely‐formatted summary lines that include the
    // multiplicative depth (labelled "mul depth:") and total gate count
    // (labelled "total gates:"). We parse those lines to extract the numbers.

    let summary = di.to_string();
    let mut depth: Option<usize> = None;
    let mut gates: Option<usize> = None;
    for line in summary.lines() {
        let cleaned = line.trim();
        if let Some(rest) = cleaned.strip_prefix("mul depth:") {
            depth = rest.trim().parse::<usize>().ok();
        } else if let Some(rest) = cleaned.strip_prefix("total gates:") {
            gates = rest.trim().parse::<usize>().ok();
        }
    }

    match (depth, gates) {
        (Some(d), Some(g)) => Ok((d, g)),
        _ => anyhow::bail!("failed to parse DepthInformer summary: {}", summary),
    }
}

// -----------------------------------------------------------------------------
// Tests (only compiled when the `measure` feature is enabled)
// -----------------------------------------------------------------------------
#[cfg(all(test, feature = "measure"))]
mod tests {
    use super::*;

    #[test]
    fn sanity_matmul_depth_rows() {
        // A very small arithmetic example: compute (1 * 2) + 1 under mod 97.
        let (depth, rows) = measure_depth_rows(|f| {
            let a = f.constant(1u16.into(), 97).unwrap();
            let b = f.constant(2u16.into(), 97).unwrap();
            let prod = f.mul(&a, &b).unwrap();
            let _sum = f.add(&a, &prod).unwrap();
            f.output(&_sum).unwrap();
            Ok(())
        })
        .expect("measurement should succeed");

        assert!(depth > 0, "depth should be positive");
        assert!(rows > 0, "row count should be positive");
    }

    #[test]
    fn matmul_4x4_depth_rows() {
        const N: usize = 4;
        const MOD: u16 = 97;

        let (depth, rows) = measure_depth_rows(|f| {
            // Create constants for two NxN matrices.
            let mut a = Vec::with_capacity(N * N);
            let mut b = Vec::with_capacity(N * N);
            for _ in 0..(N * N) {
                a.push(f.constant(3u16.into(), MOD).unwrap());
                b.push(f.constant(5u16.into(), MOD).unwrap());
            }

            // Compute C = A × B using the schoolbook algorithm.
            for i in 0..N {
                for j in 0..N {
                    // Dot-product of row i of A and col j of B.
                    let mut acc: Option<_> = None;
                    for k in 0..N {
                        let prod = f.mul(&a[i * N + k], &b[k * N + j]).unwrap();
                        acc = Some(match acc {
                            Some(prev) => f.add(&prev, &prod).unwrap(),
                            None => prod,
                        });
                    }

                    // Output the resulting cell to finalise depth tracking.
                    f.output(&acc.unwrap()).unwrap();
                }
            }

            Ok(())
        })
        .expect("measurement should succeed");

        assert!(depth > 0, "depth should be positive for matmul");
        assert!(rows > 0, "rows should be positive for matmul");
    }
}
