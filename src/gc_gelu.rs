use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, HasModulus};

pub fn gelu_poly_plaintext_mod(inputs: &[u16], modulus: u128) -> Vec<u128> {
    inputs
        .iter()
        .map(|&x| {
            let x = x as u128 % modulus;
            let x2 = (x * x) % modulus;
            let x3 = (x2 * x) % modulus;
            (x + x3) % modulus
        })
        .collect()
}

pub fn gelu_poly_plaintext_mod_u128(inputs: &[u128], modulus: u128) -> Vec<u128> {
    inputs
        .iter()
        .map(|&x| {
            let x = x % modulus;
            let x2 = (x * x) % modulus;
            let x3 = (x2 * x) % modulus;
            (x + x3) % modulus
        })
        .collect()
}

pub fn gelu_poly_gc<W, F>(
    fancy: &mut F,
    inputs: &[CrtBundle<W>],
    _modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    inputs
        .iter()
        .map(|x| {
            let x2 = fancy.crt_mul(x, x)?;
            let x3 = fancy.crt_mul(&x2, x)?;
            fancy.crt_add(x, &x3)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::from_mod_q;
    use crate::garbled_session::crt_encode_values;
    use fancy_garbling::dummy::Dummy;
    use fancy_garbling::util as numbers;

    #[test]
    fn test_gelu_poly_gc_matches_plaintext() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let inputs = vec![1_u16, 2, 4, 7];
        let input_vals: Vec<i64> = inputs.iter().map(|&v| v as i64).collect();
        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();

        let gc_outputs = gelu_poly_gc(&mut dummy, &input_bundles, modulus).unwrap();
        let revealed =
            crate::garbled_session::crt_reveal_values(&mut dummy, &gc_outputs, modulus).unwrap();

        let plaintext = gelu_poly_plaintext_mod(&inputs, modulus)
            .into_iter()
            .map(|v| from_mod_q(v, modulus))
            .collect::<Vec<_>>();

        assert_eq!(revealed, plaintext);
    }
}
