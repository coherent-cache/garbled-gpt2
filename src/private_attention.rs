use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, HasModulus};

use crate::gc_softmax;
use crate::private_linear::matmul_private_weights;

pub fn qkv_projections_private<W, F>(
    fancy: &mut F,
    input: &[CrtBundle<W>],
    qkv_weights: &[Vec<CrtBundle<W>>],
    modulus: u128,
) -> Result<(Vec<CrtBundle<W>>, Vec<CrtBundle<W>>, Vec<CrtBundle<W>>), <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    let output = matmul_private_weights(fancy, input, qkv_weights, modulus)?;
    let hidden = output.len() / 3;
    let q = output[0..hidden].to_vec();
    let k = output[hidden..2 * hidden].to_vec();
    let v = output[2 * hidden..3 * hidden].to_vec();
    Ok((q, k, v))
}

pub fn attention_scores_private<W, F>(
    fancy: &mut F,
    q: &[CrtBundle<W>],
    k: &[CrtBundle<W>],
) -> Result<CrtBundle<W>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    let mut acc = fancy.crt_mul(&q[0], &k[0])?;
    for (q_bundle, k_bundle) in q.iter().zip(k.iter()).skip(1) {
        let prod = fancy.crt_mul(q_bundle, k_bundle)?;
        acc = fancy.crt_add(&acc, &prod)?;
    }
    Ok(acc)
}

pub fn attention_output_private<W, F>(
    fancy: &mut F,
    scores: &[CrtBundle<W>],
    values: &[Vec<CrtBundle<W>>],
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    let weights = gc_softmax::softmax_approx_gc(fancy, scores, modulus)?;
    if values.is_empty() {
        return Ok(Vec::new());
    }

    let dim = values[0].len();
    let mut outputs = Vec::with_capacity(dim);
    for j in 0..dim {
        let mut acc = fancy.crt_constant_bundle(0, modulus)?;
        for (i, weight) in weights.iter().enumerate() {
            let prod = fancy.crt_mul(&values[i][j], weight)?;
            acc = fancy.crt_add(&acc, &prod)?;
        }
        outputs.push(acc);
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::from_mod_q;
    use crate::garbled_session::{crt_encode_values, crt_reveal_values};
    use crate::private_linear::encode_weight_matrix;
    use fancy_garbling::dummy::Dummy;
    use fancy_garbling::util as numbers;
    use ndarray::array;

    #[test]
    fn test_qkv_private_roundtrip() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let input_vals = vec![1_i64, -2_i64];
        let weights = array![
            [1_i16, 0_i16, 2_i16, -1_i16, 3_i16, 1_i16],
            [2_i16, -1_i16, 0_i16, 1_i16, -2_i16, 2_i16]
        ];

        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let weight_bundles = encode_weight_matrix(&mut dummy, &weights, modulus).unwrap();
        let (q, k, v) =
            qkv_projections_private(&mut dummy, &input_bundles, &weight_bundles, modulus).unwrap();

        let q_vals = crt_reveal_values(&mut dummy, &q, modulus).unwrap();
        let k_vals = crt_reveal_values(&mut dummy, &k, modulus).unwrap();
        let v_vals = crt_reveal_values(&mut dummy, &v, modulus).unwrap();

        let expected: Vec<i64> = (0..6)
            .map(|j| (0..2).map(|i| input_vals[i] * weights[(i, j)] as i64).sum())
            .collect();

        assert_eq!(q_vals, expected[0..2]);
        assert_eq!(k_vals, expected[2..4]);
        assert_eq!(v_vals, expected[4..6]);
    }

    #[test]
    fn test_attention_scores_private() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let q_vals = vec![1_i64, -2_i64, 3_i64];
        let k_vals = vec![4_i64, 1_i64, -1_i64];

        let q_bundles = crt_encode_values(&mut dummy, &q_vals, modulus).unwrap();
        let k_bundles = crt_encode_values(&mut dummy, &k_vals, modulus).unwrap();
        let score_bundle = attention_scores_private(&mut dummy, &q_bundles, &k_bundles).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &[score_bundle], modulus).unwrap();

        let expected: i64 = q_vals.iter().zip(k_vals.iter()).map(|(q, k)| q * k).sum();
        assert_eq!(revealed, vec![expected]);
    }

    #[test]
    fn test_attention_output_private() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let scores = vec![1_u16, 3_u16];
        let values = vec![vec![2_u16, 4_u16, 6_u16], vec![1_u16, 3_u16, 5_u16]];

        let score_vals: Vec<i64> = scores.iter().map(|&v| v as i64).collect();
        let score_bundles = crt_encode_values(&mut dummy, &score_vals, modulus).unwrap();

        let value_bundles: Vec<Vec<CrtBundle<_>>> = values
            .iter()
            .map(|row| {
                let vals: Vec<i64> = row.iter().map(|&v| v as i64).collect();
                crt_encode_values(&mut dummy, &vals, modulus).unwrap()
            })
            .collect();

        let outputs =
            attention_output_private(&mut dummy, &score_bundles, &value_bundles, modulus).unwrap();
        let revealed = crt_reveal_values(&mut dummy, &outputs, modulus).unwrap();

        let weights = gc_softmax::softmax_plaintext_mod(&scores, modulus);
        let expected: Vec<i64> = (0..values[0].len())
            .map(|j| {
                let mut acc = 0_u128;
                for i in 0..values.len() {
                    acc = (acc + (values[i][j] as u128) * weights[i]) % modulus;
                }
                from_mod_q(acc, modulus)
            })
            .collect();

        assert_eq!(revealed, expected);
    }
}
