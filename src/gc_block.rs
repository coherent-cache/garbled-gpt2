use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, HasModulus};

use crate::gc_gelu;
use crate::gc_layernorm;
use crate::gc_softmax;
use crate::private_attention::{
    attention_output_private, attention_scores_private, qkv_projections_private,
};
use crate::private_mlp::{fc1_private, fc2_private};

pub fn block_gc<W, F>(
    fancy: &mut F,
    input: &[CrtBundle<W>],
    qkv_weights: &[Vec<CrtBundle<W>>],
    o_weights: &[Vec<CrtBundle<W>>],
    fc1_weights: &[Vec<CrtBundle<W>>],
    fc2_weights: &[Vec<CrtBundle<W>>],
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    let (q, k, v) = qkv_projections_private(fancy, input, qkv_weights, modulus)?;
    let score = attention_scores_private(fancy, &q, &k)?;
    let attn_out = attention_output_private(fancy, &[score], &[v], modulus)?;

    let attn_proj = fc2_private(fancy, &attn_out, o_weights, modulus)?;
    let mut resid1 = Vec::with_capacity(input.len());
    for (x, y) in input.iter().zip(attn_proj.iter()) {
        resid1.push(fancy.crt_add(x, y)?);
    }
    let norm1 = gc_layernorm::layernorm_gc(fancy, &resid1, modulus)?;

    let hidden = fc1_private(fancy, &norm1, fc1_weights, modulus)?;
    let hidden = gc_gelu::gelu_poly_gc(fancy, &hidden, modulus)?;
    let mlp_out = fc2_private(fancy, &hidden, fc2_weights, modulus)?;

    let mut resid2 = Vec::with_capacity(norm1.len());
    for (x, y) in norm1.iter().zip(mlp_out.iter()) {
        resid2.push(fancy.crt_add(x, y)?);
    }
    gc_layernorm::layernorm_gc(fancy, &resid2, modulus)
}

pub fn block_plaintext_mod(
    input: &[u128],
    qkv_weights: &[Vec<u128>],
    o_weights: &[Vec<u128>],
    fc1_weights: &[Vec<u128>],
    fc2_weights: &[Vec<u128>],
    modulus: u128,
) -> Vec<u128> {
    let hidden = input.len();
    let qkv = matmul_plaintext_mod(input, qkv_weights, modulus);
    let q = &qkv[0..hidden];
    let k = &qkv[hidden..2 * hidden];
    let v = &qkv[2 * hidden..3 * hidden];

    let score = dot_plaintext_mod(q, k, modulus);
    let weights = gc_softmax::softmax_plaintext_mod_u128(&[score], modulus);
    let attn_out: Vec<u128> = v.iter().map(|&val| (val * weights[0]) % modulus).collect();

    let attn_proj = matmul_plaintext_mod(&attn_out, o_weights, modulus);
    let resid1: Vec<u128> = input
        .iter()
        .zip(attn_proj.iter())
        .map(|(&x, &y)| (x + y) % modulus)
        .collect();
    let norm1 = gc_layernorm::layernorm_plaintext_mod(&resid1, modulus);

    let hidden = matmul_plaintext_mod(&norm1, fc1_weights, modulus);
    let hidden = gc_gelu::gelu_poly_plaintext_mod_u128(&hidden, modulus);
    let mlp_out = matmul_plaintext_mod(&hidden, fc2_weights, modulus);

    let resid2: Vec<u128> = norm1
        .iter()
        .zip(mlp_out.iter())
        .map(|(&x, &y)| (x + y) % modulus)
        .collect();
    gc_layernorm::layernorm_plaintext_mod(&resid2, modulus)
}

pub fn block_two_gc<W, F>(
    fancy: &mut F,
    input: &[CrtBundle<W>],
    block1: (
        &[Vec<CrtBundle<W>>],
        &[Vec<CrtBundle<W>>],
        &[Vec<CrtBundle<W>>],
        &[Vec<CrtBundle<W>>],
    ),
    block2: (
        &[Vec<CrtBundle<W>>],
        &[Vec<CrtBundle<W>>],
        &[Vec<CrtBundle<W>>],
        &[Vec<CrtBundle<W>>],
    ),
    modulus: u128,
) -> Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
where
    W: Clone + HasModulus,
    F: Fancy<Item = W> + CrtGadgets,
{
    let (qkv1, o1, fc1_1, fc2_1) = block1;
    let (qkv2, o2, fc1_2, fc2_2) = block2;
    let out1 = block_gc(fancy, input, qkv1, o1, fc1_1, fc2_1, modulus)?;
    block_gc(fancy, &out1, qkv2, o2, fc1_2, fc2_2, modulus)
}

pub fn block_two_plaintext_mod(
    input: &[u128],
    block1: (&[Vec<u128>], &[Vec<u128>], &[Vec<u128>], &[Vec<u128>]),
    block2: (&[Vec<u128>], &[Vec<u128>], &[Vec<u128>], &[Vec<u128>]),
    modulus: u128,
) -> Vec<u128> {
    let (qkv1, o1, fc1_1, fc2_1) = block1;
    let (qkv2, o2, fc1_2, fc2_2) = block2;
    let out1 = block_plaintext_mod(input, qkv1, o1, fc1_1, fc2_1, modulus);
    block_plaintext_mod(&out1, qkv2, o2, fc1_2, fc2_2, modulus)
}

fn matmul_plaintext_mod(input: &[u128], weights: &[Vec<u128>], modulus: u128) -> Vec<u128> {
    if input.is_empty() || weights.is_empty() {
        return Vec::new();
    }
    let output_dim = weights[0].len();
    let mut out = vec![0_u128; output_dim];
    for i in 0..input.len() {
        for j in 0..output_dim {
            out[j] = (out[j] + (input[i] * weights[i][j]) % modulus) % modulus;
        }
    }
    out
}

fn dot_plaintext_mod(a: &[u128], b: &[u128], modulus: u128) -> u128 {
    a.iter()
        .zip(b.iter())
        .fold(0_u128, |acc, (&x, &y)| (acc + (x * y) % modulus) % modulus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::from_mod_q;
    use crate::garbled_session::crt_encode_values;
    use crate::private_linear::encode_weight_matrix;
    use fancy_garbling::dummy::Dummy;
    use fancy_garbling::util as numbers;
    use ndarray::array;

    #[test]
    fn test_block_gc_matches_plaintext() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let input_vals = vec![1_i64, -2_i64];
        let qkv_weights = array![
            [1_i16, 0_i16, 2_i16, -1_i16, 1_i16, -2_i16],
            [2_i16, -1_i16, 0_i16, 1_i16, 2_i16, 1_i16]
        ];
        let o_weights = array![[1_i16, -1_i16], [2_i16, 0_i16]];
        let fc1_weights = array![[1_i16, 2_i16, -1_i16], [0_i16, 1_i16, 3_i16]];
        let fc2_weights = array![[2_i16, -1_i16], [1_i16, 1_i16], [0_i16, 2_i16]];

        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let qkv_bundles = encode_weight_matrix(&mut dummy, &qkv_weights, modulus).unwrap();
        let o_bundles = encode_weight_matrix(&mut dummy, &o_weights, modulus).unwrap();
        let fc1_bundles = encode_weight_matrix(&mut dummy, &fc1_weights, modulus).unwrap();
        let fc2_bundles = encode_weight_matrix(&mut dummy, &fc2_weights, modulus).unwrap();

        let gc_output = block_gc(
            &mut dummy,
            &input_bundles,
            &qkv_bundles,
            &o_bundles,
            &fc1_bundles,
            &fc2_bundles,
            modulus,
        )
        .unwrap();
        let revealed =
            crate::garbled_session::crt_reveal_values(&mut dummy, &gc_output, modulus).unwrap();

        let input_u128: Vec<u128> = input_vals
            .iter()
            .map(|&v| crate::to_mod_q(v, modulus))
            .collect();
        let qkv_plain: Vec<Vec<u128>> = qkv_weights
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let o_plain: Vec<Vec<u128>> = o_weights
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let fc1_plain: Vec<Vec<u128>> = fc1_weights
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let fc2_plain: Vec<Vec<u128>> = fc2_weights
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();

        let plaintext = block_plaintext_mod(
            &input_u128,
            &qkv_plain,
            &o_plain,
            &fc1_plain,
            &fc2_plain,
            modulus,
        )
        .into_iter()
        .map(|v| from_mod_q(v, modulus))
        .collect::<Vec<_>>();

        assert_eq!(revealed, plaintext);
    }

    #[test]
    fn test_two_block_gc_matches_plaintext() {
        let mut dummy = Dummy::new();
        let modulus = numbers::modulus_with_width(16);

        let input_vals = vec![2_i64, -1_i64];
        let qkv1 = array![
            [1_i16, 0_i16, 2_i16, -1_i16, 1_i16, -2_i16],
            [2_i16, -1_i16, 0_i16, 1_i16, 2_i16, 1_i16]
        ];
        let o1 = array![[1_i16, -1_i16], [2_i16, 0_i16]];
        let fc1_1 = array![[1_i16, 2_i16, -1_i16], [0_i16, 1_i16, 3_i16]];
        let fc2_1 = array![[2_i16, -1_i16], [1_i16, 1_i16], [0_i16, 2_i16]];

        let qkv2 = array![
            [2_i16, 1_i16, -1_i16, 0_i16, 1_i16, 1_i16],
            [1_i16, -2_i16, 2_i16, -1_i16, 0_i16, 2_i16]
        ];
        let o2 = array![[0_i16, 1_i16], [1_i16, -1_i16]];
        let fc1_2 = array![[1_i16, -1_i16, 2_i16], [2_i16, 0_i16, -2_i16]];
        let fc2_2 = array![[1_i16, 0_i16], [2_i16, -1_i16], [1_i16, 1_i16]];

        let input_bundles = crt_encode_values(&mut dummy, &input_vals, modulus).unwrap();
        let qkv1_bundles = encode_weight_matrix(&mut dummy, &qkv1, modulus).unwrap();
        let o1_bundles = encode_weight_matrix(&mut dummy, &o1, modulus).unwrap();
        let fc1_1_bundles = encode_weight_matrix(&mut dummy, &fc1_1, modulus).unwrap();
        let fc2_1_bundles = encode_weight_matrix(&mut dummy, &fc2_1, modulus).unwrap();

        let qkv2_bundles = encode_weight_matrix(&mut dummy, &qkv2, modulus).unwrap();
        let o2_bundles = encode_weight_matrix(&mut dummy, &o2, modulus).unwrap();
        let fc1_2_bundles = encode_weight_matrix(&mut dummy, &fc1_2, modulus).unwrap();
        let fc2_2_bundles = encode_weight_matrix(&mut dummy, &fc2_2, modulus).unwrap();

        let gc_output = block_two_gc(
            &mut dummy,
            &input_bundles,
            (&qkv1_bundles, &o1_bundles, &fc1_1_bundles, &fc2_1_bundles),
            (&qkv2_bundles, &o2_bundles, &fc1_2_bundles, &fc2_2_bundles),
            modulus,
        )
        .unwrap();
        let revealed =
            crate::garbled_session::crt_reveal_values(&mut dummy, &gc_output, modulus).unwrap();

        let input_u128: Vec<u128> = input_vals
            .iter()
            .map(|&v| crate::to_mod_q(v, modulus))
            .collect();
        let qkv1_plain: Vec<Vec<u128>> = qkv1
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let o1_plain: Vec<Vec<u128>> = o1
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let fc1_1_plain: Vec<Vec<u128>> = fc1_1
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let fc2_1_plain: Vec<Vec<u128>> = fc2_1
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();

        let qkv2_plain: Vec<Vec<u128>> = qkv2
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let o2_plain: Vec<Vec<u128>> = o2
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let fc1_2_plain: Vec<Vec<u128>> = fc1_2
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();
        let fc2_2_plain: Vec<Vec<u128>> = fc2_2
            .outer_iter()
            .map(|row| {
                row.iter()
                    .map(|&v| crate::to_mod_q(v as i64, modulus))
                    .collect()
            })
            .collect();

        let plaintext = block_two_plaintext_mod(
            &input_u128,
            (&qkv1_plain, &o1_plain, &fc1_1_plain, &fc2_1_plain),
            (&qkv2_plain, &o2_plain, &fc1_2_plain, &fc2_2_plain),
            modulus,
        )
        .into_iter()
        .map(|v| from_mod_q(v, modulus))
        .collect::<Vec<_>>();

        assert_eq!(revealed, plaintext);
    }
}
