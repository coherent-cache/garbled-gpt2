use fancy_garbling::util as numbers;
use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, FancyArithmetic, HasModulus};

pub fn softmax_plaintext_mod(inputs: &[u16], modulus: u128) -> Vec<u128> {
    let exp_vals: Vec<u128> = inputs
        .iter()
        .map(|&x| exp_poly_plaintext(x as u128, modulus))
        .collect();
    let sum: u128 = exp_vals.iter().fold(0_u128, |acc, &v| (acc + v) % modulus);
    let inv_sum = crt_inverse_plaintext(sum, modulus);
    exp_vals.iter().map(|&v| (v * inv_sum) % modulus).collect()
}

pub fn softmax_plaintext_mod_u128(inputs: &[u128], modulus: u128) -> Vec<u128> {
    let exp_vals: Vec<u128> = inputs
        .iter()
        .map(|&x| exp_poly_plaintext(x % modulus, modulus))
        .collect();
    let sum: u128 = exp_vals.iter().fold(0_u128, |acc, &v| (acc + v) % modulus);
    let inv_sum = crt_inverse_plaintext(sum, modulus);
    exp_vals.iter().map(|&v| (v * inv_sum) % modulus).collect()
}

pub fn softmax_approx_gc<W, F>(
    fancy: &mut F,
    inputs: &[CrtBundle<W>],
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + FancyArithmetic + CrtGadgets,
{
    let exp_vals: Vec<CrtBundle<W>> = inputs
        .iter()
        .map(|x| exp_poly_gc(fancy, x, modulus))
        .collect::<Result<Vec<_>, _>>()?;

    let mut sum = fancy.crt_constant_bundle(0, modulus)?;
    for exp in &exp_vals {
        sum = fancy.crt_add(&sum, exp)?;
    }

    let inv_sum = crt_inverse_gc(fancy, &sum)?;
    exp_vals
        .iter()
        .map(|exp| fancy.crt_mul(exp, &inv_sum))
        .collect()
}

fn exp_poly_plaintext(x: u128, modulus: u128) -> u128 {
    let x2 = (x * x) % modulus;
    (1 + x + x2) % modulus
}

fn exp_poly_gc<W, F>(
    fancy: &mut F,
    x: &CrtBundle<W>,
    modulus: u128,
) -> Result<CrtBundle<W>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + FancyArithmetic + CrtGadgets,
{
    let one = fancy.crt_constant_bundle(1, modulus)?;
    let x2 = fancy.crt_mul(x, x)?;
    let tmp = fancy.crt_add(&one, x)?;
    fancy.crt_add(&tmp, &x2)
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

    #[test]
    fn test_softmax_gc_matches_plaintext() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let inputs = vec![1_u16, 2, 4];
        let input_vals: Vec<i64> = inputs.iter().map(|&v| v as i64).collect();
        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();

        let gc_outputs = softmax_approx_gc(&mut dummy, &input_bundles, modulus).unwrap();
        let revealed =
            crate::garbled_session::crt_reveal_values(&mut dummy, &gc_outputs, modulus).unwrap();

        let plaintext = softmax_plaintext_mod(&inputs, modulus)
            .into_iter()
            .map(|v| from_mod_q(v, modulus))
            .collect::<Vec<_>>();

        assert_eq!(revealed, plaintext);
    }
}
