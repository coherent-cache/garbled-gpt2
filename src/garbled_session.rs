use fancy_garbling::util as numbers;
use fancy_garbling::{CrtBundle, Fancy, FancyInput, FancyReveal, HasModulus};

use crate::{from_mod_q, to_mod_q};

pub fn crt_encode_values<W, F>(
    fancy: &mut F,
    values: &[i64],
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as FancyInput>::Error>
where
    W: Clone + HasModulus,
    F: FancyInput<Item = W>,
{
    values
        .iter()
        .map(|&v| fancy.crt_encode(to_mod_q(v, modulus), modulus))
        .collect()
}

pub fn crt_receive_values<W, F>(
    fancy: &mut F,
    len: usize,
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as FancyInput>::Error>
where
    W: Clone + HasModulus,
    F: FancyInput<Item = W>,
{
    fancy.crt_receive_many(len, modulus)
}

pub fn crt_reveal_values<W, F>(
    fancy: &mut F,
    bundles: &[CrtBundle<W>],
    modulus: u128,
) -> Result<Vec<i64>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + FancyReveal<Item = W>,
{
    let primes = numbers::factor(modulus);
    bundles
        .iter()
        .map(|bundle| {
            let residues = fancy.reveal_bundle(bundle)?;
            let value = numbers::crt_inv(&residues, &primes);
            Ok(from_mod_q(value, modulus))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fancy_garbling::dummy::Dummy;

    #[test]
    fn test_crt_roundtrip_dummy() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);
        let values = vec![1_i64, -2, 123, -45];

        let bundles = crt_encode_values(&mut dummy, &values, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &bundles, modulus).unwrap();

        assert_eq!(values, revealed);
    }
}
