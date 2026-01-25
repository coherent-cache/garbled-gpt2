use fancy_garbling::util as numbers;
use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, FancyArithmetic, HasModulus};

pub fn layernorm_plaintext_mod(inputs: &[u128], modulus: u128) -> Vec<u128> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let sum = inputs.iter().fold(0_u128, |acc, &v| (acc + v) % modulus);
    let mean = sum;
    let diffs: Vec<u128> = inputs
        .iter()
        .map(|&v| (v + modulus - mean) % modulus)
        .collect();
    let sum_sq = diffs
        .iter()
        .fold(0_u128, |acc, &v| (acc + (v * v) % modulus) % modulus);
    let inv_std = crt_inverse_plaintext((sum_sq + 1) % modulus, modulus);
    diffs.iter().map(|&v| (v * inv_std) % modulus).collect()
}

pub fn layernorm_gc<W, F>(
    fancy: &mut F,
    inputs: &[CrtBundle<W>],
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + FancyArithmetic + CrtGadgets,
{
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let mut sum = fancy.crt_constant_bundle(0, modulus)?;
    for x in inputs {
        sum = fancy.crt_add(&sum, x)?;
    }
    let mean = sum;

    let mut diffs = Vec::with_capacity(inputs.len());
    for x in inputs {
        diffs.push(fancy.crt_sub(x, &mean)?);
    }

    let mut sum_sq = fancy.crt_constant_bundle(0, modulus)?;
    for diff in &diffs {
        let sq = fancy.crt_mul(diff, diff)?;
        sum_sq = fancy.crt_add(&sum_sq, &sq)?;
    }
    let one = fancy.crt_constant_bundle(1, modulus)?;
    let sum_sq = fancy.crt_add(&sum_sq, &one)?;
    let inv_std = crt_inverse_gc(fancy, &sum_sq)?;

    diffs
        .iter()
        .map(|diff| fancy.crt_mul(diff, &inv_std))
        .collect()
}

fn crt_inverse_plaintext(value: u128, modulus: u128) -> u128 {
    let primes = numbers::factor(modulus);
    let residues: Vec<u16> = primes
        .iter()
        .map(|&p| {
            let r = (value % p as u128) as i128;
            if r == 0 {
                0
            } else {
                numbers::inv(r, p as i128) as u16
            }
        })
        .collect();
    numbers::crt_inv(&residues, &primes)
}

fn crt_inverse_gc<W, F>(
    fancy: &mut F,
    x: &CrtBundle<W>,
) -> Result<CrtBundle<W>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + FancyArithmetic,
{
    let wires = x
        .wires()
        .iter()
        .map(|wire| {
            let p = wire.modulus();
            let table: Vec<u16> = (0..p)
                .map(|v| {
                    if v == 0 {
                        0
                    } else {
                        numbers::inv(v as i128, p as i128) as u16
                    }
                })
                .collect();
            fancy.proj(wire, p, Some(table))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CrtBundle::new(wires))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::from_mod_q;
    use crate::garbled_session::crt_encode_values;
    use fancy_garbling::dummy::Dummy;
    use fancy_garbling::util as numbers;

    #[test]
    fn test_layernorm_gc_matches_plaintext() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let inputs = vec![1_u16, 2, 4, 7];
        let input_vals: Vec<i64> = inputs.iter().map(|&v| v as i64).collect();
        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();

        let gc_outputs = layernorm_gc(&mut dummy, &input_bundles, modulus).unwrap();
        let revealed =
            crate::garbled_session::crt_reveal_values(&mut dummy, &gc_outputs, modulus).unwrap();

        let inputs_u128: Vec<u128> = inputs.iter().map(|&v| v as u128).collect();
        let plaintext = layernorm_plaintext_mod(&inputs_u128, modulus)
            .into_iter()
            .map(|v| from_mod_q(v, modulus))
            .collect::<Vec<_>>();

        assert_eq!(revealed, plaintext);
    }
}
