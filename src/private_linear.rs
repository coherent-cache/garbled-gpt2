use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, FancyInput, HasModulus};
use ndarray::Array2;

use crate::to_mod_q;

pub fn encode_weight_matrix<W, F>(
    fancy: &mut F,
    weights: &Array2<i16>,
    modulus: u128,
) -> Result<Vec<Vec<CrtBundle<W>>>, <F as FancyInput>::Error>
where
    W: Clone + HasModulus,
    F: FancyInput<Item = W>,
{
    let (input_dim, output_dim) = weights.dim();
    let mut bundles = vec![Vec::with_capacity(output_dim); input_dim];

    for i in 0..input_dim {
        for j in 0..output_dim {
            let weight = weights[(i, j)] as i64;
            let bundle = fancy.crt_encode(to_mod_q(weight, modulus), modulus)?;
            bundles[i].push(bundle);
        }
    }

    Ok(bundles)
}

pub fn matmul_private_weights<W, F>(
    fancy: &mut F,
    input: &[CrtBundle<W>],
    weights: &[Vec<CrtBundle<W>>],
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    let input_dim = input.len();
    let output_dim = weights.first().map(|row| row.len()).unwrap_or(0);

    if input_dim == 0 || output_dim == 0 {
        return Ok(Vec::new());
    }

    let mut outputs = Vec::with_capacity(output_dim);
    for j in 0..output_dim {
        let mut acc = fancy.crt_constant_bundle(0, modulus)?;
        for i in 0..input_dim {
            let prod = fancy.crt_mul(&input[i], &weights[i][j])?;
            acc = fancy.crt_add(&acc, &prod)?;
        }
        outputs.push(acc);
    }

    Ok(outputs)
}

pub fn receive_weight_matrix<W, F>(
    fancy: &mut F,
    input_dim: usize,
    output_dim: usize,
    modulus: u128,
) -> Result<Vec<Vec<CrtBundle<W>>>, <F as FancyInput>::Error>
where
    W: Clone + HasModulus,
    F: FancyInput<Item = W>,
{
    let flat = fancy.crt_receive_many(input_dim * output_dim, modulus)?;
    let mut bundles = vec![Vec::with_capacity(output_dim); input_dim];
    for i in 0..input_dim {
        for j in 0..output_dim {
            bundles[i].push(flat[i * output_dim + j].clone());
        }
    }
    Ok(bundles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garbled_session::{crt_encode_values, crt_reveal_values};
    use fancy_garbling::dummy::Dummy;
    use fancy_garbling::util as numbers;
    use ndarray::array;

    #[test]
    fn test_private_matmul_1x1() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let weights = array![[3_i16]];
        let input_vals = vec![2_i64];

        let weight_bundles = encode_weight_matrix(&mut dummy, &weights, modulus).unwrap();
        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let outputs =
            matmul_private_weights(&mut dummy, &input_bundles, &weight_bundles, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &outputs, modulus).unwrap();

        assert_eq!(revealed, vec![6]);
    }

    #[test]
    fn test_private_matmul_2x2() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let weights = array![[1_i16, 2_i16], [3_i16, 4_i16]];
        let input_vals = vec![1_i64, -1_i64];

        let weight_bundles = encode_weight_matrix(&mut dummy, &weights, modulus).unwrap();
        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let outputs =
            matmul_private_weights(&mut dummy, &input_bundles, &weight_bundles, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &outputs, modulus).unwrap();

        assert_eq!(revealed, vec![-2, -2]);
    }

    #[test]
    fn test_private_matmul_4x8() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let weights = Array2::from_shape_fn((4, 8), |(i, j)| (i as i16) - (j as i16));
        let input_vals = vec![1_i64, 2, 3, 4];

        let weight_bundles = encode_weight_matrix(&mut dummy, &weights, modulus).unwrap();
        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let outputs =
            matmul_private_weights(&mut dummy, &input_bundles, &weight_bundles, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &outputs, modulus).unwrap();

        let expected: Vec<i64> = (0..8)
            .map(|j| {
                (0..4)
                    .map(|i| input_vals[i] * ((i as i64) - (j as i64)))
                    .sum()
            })
            .collect();

        assert_eq!(revealed, expected);
    }
}
