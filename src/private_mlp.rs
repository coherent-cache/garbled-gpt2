use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, HasModulus};

use crate::private_linear::matmul_private_weights;

pub fn fc1_private<W, F>(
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

pub fn fc2_private<W, F>(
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
    fn test_fc1_private() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let input_vals = vec![1_i64, -2_i64];
        let weights = array![[2_i16, 3_i16, -1_i16], [4_i16, -2_i16, 5_i16]];

        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let weight_bundles = encode_weight_matrix(&mut dummy, &weights, modulus).unwrap();
        let outputs = fc1_private(&mut dummy, &input_bundles, &weight_bundles, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &outputs, modulus).unwrap();

        let expected: Vec<i64> = (0..3)
            .map(|j| (0..2).map(|i| input_vals[i] * weights[(i, j)] as i64).sum())
            .collect();

        assert_eq!(revealed, expected);
    }

    #[test]
    fn test_fc2_private() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let input_vals = vec![3_i64, -1_i64, 2_i64];
        let weights = array![[1_i16, 2_i16], [-3_i16, 4_i16], [5_i16, -2_i16]];

        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let weight_bundles = encode_weight_matrix(&mut dummy, &weights, modulus).unwrap();
        let outputs = fc2_private(&mut dummy, &input_bundles, &weight_bundles, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &outputs, modulus).unwrap();

        let expected: Vec<i64> = (0..2)
            .map(|j| (0..3).map(|i| input_vals[i] * weights[(i, j)] as i64).sum())
            .collect();

        assert_eq!(revealed, expected);
    }
}
