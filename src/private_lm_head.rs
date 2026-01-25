use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, HasModulus};

use crate::private_linear::matmul_private_weights;

pub fn lm_head_private<W, F>(
    fancy: &mut F,
    input: &[CrtBundle<W>],
    weights: &[Vec<CrtBundle<W>>],
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    matmul_private_weights(fancy, input, weights, modulus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garbled_session::{crt_encode_values, crt_reveal_values};
    use crate::private_linear::encode_weight_matrix;
    use fancy_garbling::dummy::Dummy;
    use fancy_garbling::util as numbers;
    use ndarray::array;

    #[test]
    fn test_lm_head_private_logits() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let input_vals = vec![2_i64, -1_i64, 3_i64];
        let weights = array![
            [1_i16, 0_i16, -2_i16],
            [2_i16, 1_i16, 1_i16],
            [-1_i16, 2_i16, 0_i16]
        ];

        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let weight_bundles = encode_weight_matrix(&mut dummy, &weights, modulus).unwrap();
        let outputs =
            lm_head_private(&mut dummy, &input_bundles, &weight_bundles, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &outputs, modulus).unwrap();

        let expected: Vec<i64> = (0..3)
            .map(|j| (0..3).map(|i| input_vals[i] * weights[(i, j)] as i64).sum())
            .collect();

        assert_eq!(revealed, expected);
    }
}
