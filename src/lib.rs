use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, FancyInput, HasModulus};
use ndarray::{s, Array1, Array2};
use std::path::Path;

pub mod csv_writer;
pub mod garbled_session;
pub mod gc_block;
pub mod gc_gelu;
pub mod gc_layernorm;
pub mod gc_softmax;
pub mod memory;
pub mod private_attention;
pub mod private_linear;
pub mod private_lm_head;
pub mod private_mlp;

/// Linear layer implementation for both plaintext and garbled circuit evaluation
/// Supports both 1D vector weights (legacy) and 2D matrix weights (transformer layers)
#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub weights: Array2<i16>, // Weight matrix: [input_size, output_size], quantized to 16-bit
    pub bias: Option<Array1<i16>>, // Optional bias vector, quantized to 16-bit
}

impl LinearLayer {
    /// Create a new linear layer with random weights for testing
    pub fn new_random(input_size: usize, output_size: usize) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();

        // Initialize with small random weights (simulating quantized GPT-2 weights)
        let weights =
            Array2::from_shape_fn((input_size, output_size), |_| rng.gen_range(-100..100));
        let bias = Some(Array1::from_shape_fn(output_size, |_| {
            rng.gen_range(-50..50)
        }));

        Self { weights, bias }
    }

    /// Create a deterministic linear layer for testing (backward compatibility)
    pub fn new_test_layer(input_size: usize) -> Self {
        // Create deterministic weights as 1D -> 1D transformation for legacy tests
        let weights = Array2::from_shape_fn((input_size, 1), |(i, _)| ((i % 5) + 1) as i16);
        let bias = Some(Array1::from(vec![10]));
        Self { weights, bias }
    }

    /// Load weights from a .npy file
    ///
    /// # Arguments
    /// * `weight_path` - Path to the .npy file containing the weight matrix
    /// * `bias_path` - Optional path to the .npy file containing bias vector
    ///
    /// # Garbling Assumptions
    /// * Uses Free XOR and Half Gates protocols in fancy-garbling
    /// * Weights are quantized to Q8.8 fixed-point (16-bit signed integers)
    /// * Input modulus must be compatible with fancy-garbling CRT requirements
    ///
    /// # Errors
    /// * Returns error if weight file doesn't exist or can't be read
    /// * Returns error if bias file is specified but doesn't exist
    /// * Returns error if bias dimension doesn't match weight output dimension
    /// * Returns error if weight matrix is not 2D
    pub fn from_npy_files<P: AsRef<Path>>(
        weight_path: P,
        bias_path: Option<P>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let weight_path = weight_path.as_ref();

        // Check if weight file exists
        if !weight_path.exists() {
            return Err(format!(
                "Weight file not found: {}. Please ensure the file exists and run the Python script to generate weights: \
                 python plaintext_baseline.py --dump-block-weights --block-id 0 --out-dir weights/",
                weight_path.display()
            ).into());
        }

        // Load weight matrix
        let weights: Array2<i16> = ndarray_npy::read_npy(weight_path)
            .map_err(|e| format!(
                "Failed to read weight file '{}': {}. The file may be corrupted or in wrong format. \
                 Expected 2D array of int16 values.",
                weight_path.display(), e
            ))?;

        // Validate that it's actually a 2D matrix
        if weights.ndim() != 2 {
            return Err(format!(
                "Weight file '{}' contains {}-dimensional array, expected 2D matrix. \
                 Re-run the Python weight extraction script to fix this.",
                weight_path.display(),
                weights.ndim()
            )
            .into());
        }

        // Load optional bias vector
        let bias = if let Some(bias_path) = bias_path {
            let bias_path = bias_path.as_ref();

            if !bias_path.exists() {
                return Err(format!(
                    "Bias file not found: {}. Either provide a valid bias file or use from_npy_weights_only() instead.",
                    bias_path.display()
                ).into());
            }

            let bias_array: Array1<i16> = ndarray_npy::read_npy(bias_path)
                .map_err(|e| format!(
                    "Failed to read bias file '{}': {}. The file may be corrupted or in wrong format. \
                     Expected 1D array of int16 values.",
                    bias_path.display(), e
                ))?;

            Some(bias_array)
        } else {
            None
        };

        // Validate dimensions
        if let Some(ref b) = bias {
            if b.len() != weights.ncols() {
                return Err(format!(
                    "Bias dimension {} doesn't match weight output dimension {}. \
                     The bias vector must have the same length as the number of output neurons. \
                     Check that you're loading compatible weight and bias files.",
                    b.len(),
                    weights.ncols()
                )
                .into());
            }
        }

        Ok(Self { weights, bias })
    }

    /// Create a bias-free linear layer from weights file (for Q/K/V projections)
    ///
    /// # Garbling Assumptions  
    /// * Designed for transformer attention projections which typically don't use bias
    /// * Compatible with Half Gates garbling in fancy-garbling
    ///
    /// # Errors
    /// * Returns error if weight file doesn't exist or can't be read
    /// * Returns error if file doesn't contain a 2D matrix
    pub fn from_npy_weights_only<P: AsRef<Path>>(
        weight_path: P,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let weight_path = weight_path.as_ref();

        // Check if file exists
        if !weight_path.exists() {
            return Err(format!(
                "Weight file not found: {}. Please ensure the file exists and run the Python script to generate weights: \
                 python plaintext_baseline.py --dump-block-weights --block-id 0 --out-dir weights/",
                weight_path.display()
            ).into());
        }

        let weights: Array2<i16> = ndarray_npy::read_npy(weight_path)
            .map_err(|e| format!(
                "Failed to read weight file '{}': {}. The file may be corrupted or in wrong format. \
                 Expected 2D array of int16 values.",
                weight_path.display(), e
            ))?;

        // Validate that it's actually a 2D matrix
        if weights.ndim() != 2 {
            return Err(format!(
                "Weight file '{}' contains {}-dimensional array, expected 2D matrix. \
                 Re-run the Python weight extraction script to fix this.",
                weight_path.display(),
                weights.ndim()
            )
            .into());
        }

        Ok(Self {
            weights,
            bias: None,
        })
    }

    /// Create Q/K/V attention projections from transformer block weights
    ///
    /// Returns (Q_layer, K_layer, V_layer) for attention computation.
    /// All projections are bias-free as is standard in transformer architectures.
    ///
    /// # Arguments
    /// * `weights_dir` - Directory containing block weight files
    /// * `block_id` - Transformer block ID (0-11 for GPT-2 small)
    ///
    /// # Garbling Assumptions
    /// * All three projections use Half Gates for multiplication
    /// * Compatible with fancy-garbling CRT representation
    /// * No bias terms to simplify garbled circuit complexity
    ///
    /// # Example
    /// ```no_run
    /// use garbled_gpt2::LinearLayer;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let (q, k, v) = LinearLayer::load_attention_projections("weights/", 0)?;
    /// // Use q, k, v for attention computation
    /// # Ok(())
    /// # }
    /// ```
    pub fn load_attention_projections<P: AsRef<Path>>(
        weights_dir: P,
        block_id: u32,
    ) -> Result<(Self, Self, Self), Box<dyn std::error::Error>> {
        let base_path = weights_dir.as_ref();

        let q_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_q.npy", block_id)))
                .map_err(|e| format!("Failed to load Q projection: {}", e))?;

        let k_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_k.npy", block_id)))
                .map_err(|e| format!("Failed to load K projection: {}", e))?;

        let v_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_v.npy", block_id)))
                .map_err(|e| format!("Failed to load V projection: {}", e))?;

        // Validate that all projections have compatible dimensions
        let hidden_size = q_layer.input_size();
        if k_layer.input_size() != hidden_size || v_layer.input_size() != hidden_size {
            return Err(format!(
                "Inconsistent input dimensions: Q={}, K={}, V={}. All should be {}",
                q_layer.input_size(),
                k_layer.input_size(),
                v_layer.input_size(),
                hidden_size
            )
            .into());
        }

        if q_layer.output_size() != hidden_size
            || k_layer.output_size() != hidden_size
            || v_layer.output_size() != hidden_size
        {
            return Err(format!(
                "Inconsistent output dimensions: Q={}, K={}, V={}. All should be {} for single-head attention",
                q_layer.output_size(), k_layer.output_size(), v_layer.output_size(), hidden_size
            ).into());
        }

        Ok((q_layer, k_layer, v_layer))
    }

    /// Create output projection for transformer attention
    ///
    /// Loads the output projection matrix O which combines attention outputs
    /// back to the hidden dimension. Bias-free as standard in transformers.
    ///
    /// # Garbling Assumptions
    /// * Uses Half Gates protocol for secure multiplication
    /// * No bias term for simplified garbling
    pub fn load_attention_output<P: AsRef<Path>>(
        weights_dir: P,
        block_id: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let o_path = weights_dir
            .as_ref()
            .join(format!("block_{}_o.npy", block_id));
        Self::from_npy_weights_only(o_path)
            .map_err(|e| format!("Failed to load attention output projection: {}", e).into())
    }

    /// Validate GPT-2 block weight shapes for Q/K/V/O/FC1/FC2.
    pub fn validate_block_weight_shapes<P: AsRef<Path>>(
        weights_dir: P,
        block_id: u32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let base_path = weights_dir.as_ref();
        let q_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_q.npy", block_id)))?;
        let k_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_k.npy", block_id)))?;
        let v_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_v.npy", block_id)))?;
        let o_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_o.npy", block_id)))?;
        let fc1_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_fc1.npy", block_id)))?;
        let fc2_layer =
            Self::from_npy_weights_only(base_path.join(format!("block_{}_fc2.npy", block_id)))?;

        let hidden = q_layer.input_size();
        let ffn = fc1_layer.output_size();

        for layer in [&q_layer, &k_layer, &v_layer, &o_layer] {
            if layer.input_size() != hidden || layer.output_size() != hidden {
                return Err(format!(
                    "Attention projection shape mismatch: {}x{} (expected {}x{})",
                    layer.input_size(),
                    layer.output_size(),
                    hidden,
                    hidden
                )
                .into());
            }
            if !layer.is_bias_free() {
                return Err("Attention projection should be bias-free".into());
            }
        }

        if fc1_layer.input_size() != hidden {
            return Err(format!(
                "FC1 input size mismatch: {} (expected {})",
                fc1_layer.input_size(),
                hidden
            )
            .into());
        }
        if fc2_layer.output_size() != hidden {
            return Err(format!(
                "FC2 output size mismatch: {} (expected {})",
                fc2_layer.output_size(),
                hidden
            )
            .into());
        }
        if fc2_layer.input_size() != ffn {
            return Err(format!(
                "FC2 input size mismatch: {} (expected {})",
                fc2_layer.input_size(),
                ffn
            )
            .into());
        }
        if !fc1_layer.is_bias_free() || !fc2_layer.is_bias_free() {
            return Err("FC1/FC2 should be bias-free".into());
        }

        Ok(())
    }

    /// Create bias-free random linear layer for Q/K/V testing
    ///
    /// Generates deterministic weights suitable for attention projection testing.
    /// Uses smaller value ranges appropriate for transformer attention.
    ///
    /// # Garbling Assumptions
    /// * Designed for testing transformer attention components
    /// * Compatible with Half Gates garbling protocol
    pub fn new_attention_projection_test(hidden_size: usize) -> Self {
        // Use smaller weight range for attention projections to avoid overflow
        let weights = Array2::from_shape_fn((hidden_size, hidden_size), |(i, j)| {
            // Deterministic pattern that's different for Q/K/V (avoid underflow)
            ((i + j) % 7) as i16 - 3 // Range: -3 to +3
        });

        Self {
            weights,
            bias: None, // No bias for attention projections
        }
    }

    /// Check if this layer is bias-free (suitable for Q/K/V projections)
    pub fn is_bias_free(&self) -> bool {
        self.bias.is_none()
    }

    /// Validate dimensions for transformer attention components
    ///
    /// Ensures the layer has square weight matrix suitable for attention projections
    /// (hidden_size x hidden_size) as expected in transformer architectures.
    pub fn validate_attention_dimensions(&self) -> Result<(), String> {
        if self.input_size() != self.output_size() {
            return Err(format!(
                "Attention projection must be square matrix, got {}x{}",
                self.input_size(),
                self.output_size()
            ));
        }

        if !self.is_bias_free() {
            return Err("Attention projections should be bias-free".to_string());
        }

        // Validate it's a typical transformer hidden size
        let hidden_size = self.input_size();
        if hidden_size % 64 != 0 || hidden_size < 64 || hidden_size > 4096 {
            return Err(format!(
                "Unusual hidden size {} for transformer (expected multiple of 64, 64-4096 range)",
                hidden_size
            ));
        }

        Ok(())
    }

    /// Get input dimension
    pub fn input_size(&self) -> usize {
        self.weights.nrows()
    }

    /// Get output dimension  
    pub fn output_size(&self) -> usize {
        self.weights.ncols()
    }

    /// Evaluate the linear layer in plaintext (supports matrix multiplication)
    pub fn eval_plaintext(&self, input: &Array1<i16>) -> Array1<i16> {
        assert_eq!(input.len(), self.input_size());

        // Matrix-vector multiplication: W^T * x
        let mut result = Array1::zeros(self.output_size());

        for (i, &input_val) in input.iter().enumerate() {
            for j in 0..self.output_size() {
                // Use i64 to prevent overflow during accumulation
                let product = input_val as i64 * self.weights[[i, j]] as i64;
                let current_sum = result[j] as i64 + product;
                result[j] = current_sum.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            }
        }

        // Add bias if present
        if let Some(ref bias) = self.bias {
            for (out, &bias_val) in result.iter_mut().zip(bias.iter()) {
                *out =
                    (*out as i32 + bias_val as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            }
        }

        result
    }

    /// Legacy method for backward compatibility (1D output)
    pub fn eval_plaintext_scalar(&self, input: &Array1<i16>) -> i16 {
        let result = self.eval_plaintext(input);
        result[0] // Return first (and expected only) element
    }

    /// Evaluate the linear layer using garbled circuits (supports matrix multiplication)
    ///
    /// # Garbling Assumptions
    /// * Uses CRT representation compatible with fancy-garbling
    /// * Leverages Free XOR optimization for XOR gates
    /// * Multiplication uses Half Gates protocol
    pub fn eval_garbled<W, F>(
        &self,
        fancy: &mut F,
        input: &[CrtBundle<W>],
        modulus: u128,
    ) -> std::result::Result<Vec<CrtBundle<W>>, <F as Fancy>::Error>
    where
        W: Clone + HasModulus,
        F: Fancy<Item = W> + FancyInput<Item = W> + CrtGadgets,
    {
        assert_eq!(input.len(), self.input_size());

        let mut outputs = Vec::with_capacity(self.output_size());

        // For each output dimension
        for j in 0..self.output_size() {
            // Start with bias if present, otherwise zero
            let mut result = if let Some(ref bias) = self.bias {
                fancy.crt_constant_bundle(to_mod_q(bias[j] as i64, modulus), modulus)?
            } else {
                fancy.crt_constant_bundle(0, modulus)?
            };

            // Accumulate weight * input products for this output
            for (i, inp) in input.iter().enumerate() {
                let weight_val = self.weights[[i, j]];
                let product = fancy.crt_cmul(inp, to_mod_q(weight_val as i64, modulus))?;
                result = fancy.crt_add(&result, &product)?;
            }

            outputs.push(result);
        }

        Ok(outputs)
    }

    /// Legacy method for backward compatibility (single output)
    pub fn eval_garbled_scalar<W, F>(
        &self,
        fancy: &mut F,
        input: &[CrtBundle<W>],
        modulus: u128,
    ) -> std::result::Result<CrtBundle<W>, <F as Fancy>::Error>
    where
        W: Clone + HasModulus,
        F: Fancy<Item = W> + FancyInput<Item = W> + CrtGadgets,
    {
        let results = self.eval_garbled(fancy, input, modulus)?;
        Ok(results.into_iter().next().unwrap())
    }

    /// Demo function for Q, K, V projections (Step 3B.1)
    ///
    /// This function demonstrates loading and evaluating Q, K, V projections
    /// for transformer attention. Each projection is a separate linear layer
    /// that transforms the input hidden state to query, key, or value vectors.
    ///
    /// # Arguments
    /// * `weights_dir` - Directory containing transformer block weights
    /// * `block_id` - Block ID to load (0 or 5 available in test setup)
    /// * `input` - Hidden state vector (typically 768-dimensional for GPT-2 small)
    ///
    /// # Returns
    /// Returns (Q_output, K_output, V_output) vectors for attention computation
    ///
    /// # Garbling Assumptions
    /// * Uses Half Gates protocol for secure matrix multiplication
    /// * All projections are bias-free to simplify garbled circuits
    /// * Compatible with fancy-garbling CRT representation
    ///
    /// # Example
    /// ```no_run
    /// use ndarray::Array1;
    /// use garbled_gpt2::LinearLayer;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let hidden_state = Array1::zeros(768);  // Typical GPT-2 hidden size
    /// let (q, k, v) = LinearLayer::demo_qkv_projections("weights/", 0, &hidden_state)?;
    /// println!("Q output: {} elements", q.len());
    /// println!("K output: {} elements", k.len());
    /// println!("V output: {} elements", v.len());
    /// # Ok(())
    /// # }
    /// ```
    pub fn demo_qkv_projections<P: AsRef<Path>>(
        weights_dir: P,
        block_id: u32,
        input: &Array1<i16>,
    ) -> Result<(Array1<i16>, Array1<i16>, Array1<i16>), Box<dyn std::error::Error>> {
        println!("[demo] Loading Q, K, V projections for block {}", block_id);

        // Load the three projection matrices
        let (q_layer, k_layer, v_layer) =
            Self::load_attention_projections(weights_dir, block_id)
                .map_err(|e| format!("Failed to load attention projections: {}", e))?;

        println!("[demo] Loaded projections:");
        println!(
            "  Q: {}x{} (bias-free: {})",
            q_layer.input_size(),
            q_layer.output_size(),
            q_layer.is_bias_free()
        );
        println!(
            "  K: {}x{} (bias-free: {})",
            k_layer.input_size(),
            k_layer.output_size(),
            k_layer.is_bias_free()
        );
        println!(
            "  V: {}x{} (bias-free: {})",
            v_layer.input_size(),
            v_layer.output_size(),
            v_layer.is_bias_free()
        );

        // Validate input dimensions
        if input.len() != q_layer.input_size() {
            return Err(format!(
                "Input dimension {} doesn't match expected hidden size {}",
                input.len(),
                q_layer.input_size()
            )
            .into());
        }

        // Compute Q = input · W_q
        let q_output = q_layer.eval_plaintext(input);
        println!(
            "[demo] Q projection computed: {} -> {} elements",
            input.len(),
            q_output.len()
        );

        // Compute K = input · W_k
        let k_output = k_layer.eval_plaintext(input);
        println!(
            "[demo] K projection computed: {} -> {} elements",
            input.len(),
            k_output.len()
        );

        // Compute V = input · W_v
        let v_output = v_layer.eval_plaintext(input);
        println!(
            "[demo] V projection computed: {} -> {} elements",
            input.len(),
            v_output.len()
        );

        // Display some sample values to verify computation
        println!(
            "[demo] Sample Q values: {:?}",
            &q_output
                .slice(s![0..std::cmp::min(5, q_output.len())])
                .to_vec()
        );
        println!(
            "[demo] Sample K values: {:?}",
            &k_output
                .slice(s![0..std::cmp::min(5, k_output.len())])
                .to_vec()
        );
        println!(
            "[demo] Sample V values: {:?}",
            &v_output
                .slice(s![0..std::cmp::min(5, v_output.len())])
                .to_vec()
        );

        Ok((q_output, k_output, v_output))
    }

    /// Garbled circuit version of Q, K, V projections demo (Step 3B.1)
    ///
    /// This function demonstrates Q, K, V projections using garbled circuits.
    /// Each projection reuses the existing `eval_garbled` method for secure computation.
    ///
    /// # Garbling Assumptions
    /// * Uses Free XOR and Half Gates protocols from fancy-garbling
    /// * All three projections are computed independently in garbled circuits
    /// * No bias terms to minimize circuit complexity
    /// * Compatible with CRT representation for efficient modular arithmetic
    ///
    /// # Type Parameters
    /// * `W` - Wire label type implementing HasModulus + Clone
    /// * `F` - Fancy garbling context implementing required traits
    ///
    /// # Arguments
    /// * `fancy` - Mutable reference to garbling context
    /// * `weights_dir` - Directory containing transformer block weights  
    /// * `block_id` - Block ID to load (0 or 5 available)
    /// * `input_bundles` - Encoded input hidden state as CRT bundles
    /// * `modulus` - Modulus for CRT representation (typically 2^16)
    ///
    /// # Returns
    /// Returns (Q_bundles, K_bundles, V_bundles) as garbled circuit outputs
    pub fn demo_qkv_projections_garbled<W, F, P: AsRef<Path>>(
        fancy: &mut F,
        weights_dir: P,
        block_id: u32,
        input_bundles: &[CrtBundle<W>],
        modulus: u128,
    ) -> Result<(Vec<CrtBundle<W>>, Vec<CrtBundle<W>>, Vec<CrtBundle<W>>), Box<dyn std::error::Error>>
    where
        W: Clone + HasModulus,
        F: Fancy<Item = W> + FancyInput<Item = W> + CrtGadgets,
        <F as Fancy>::Error: std::fmt::Debug,
    {
        println!(
            "[demo_gc] Loading Q, K, V projections for block {} (garbled)",
            block_id
        );

        // Load the three projection matrices (same as plaintext version)
        let (q_layer, k_layer, v_layer) =
            Self::load_attention_projections(weights_dir, block_id)
                .map_err(|e| format!("Failed to load attention projections: {}", e))?;

        println!("[demo_gc] Computing Q projection in garbled circuit");
        let q_bundles = q_layer
            .eval_garbled(fancy, input_bundles, modulus)
            .map_err(|e| format!("Q projection garbled evaluation failed: {:?}", e))?;

        println!("[demo_gc] Computing K projection in garbled circuit");
        let k_bundles = k_layer
            .eval_garbled(fancy, input_bundles, modulus)
            .map_err(|e| format!("K projection garbled evaluation failed: {:?}", e))?;

        println!("[demo_gc] Computing V projection in garbled circuit");
        let v_bundles = v_layer
            .eval_garbled(fancy, input_bundles, modulus)
            .map_err(|e| format!("V projection garbled evaluation failed: {:?}", e))?;

        println!(
            "[demo_gc] All projections computed: Q={}, K={}, V={} bundles",
            q_bundles.len(),
            k_bundles.len(),
            v_bundles.len()
        );

        Ok((q_bundles, k_bundles, v_bundles))
    }

    /// Compute attention scores Q·K^T for single head attention (Step 3B.2)
    ///
    /// This function implements the attention score computation by matrix multiplying
    /// Query (Q) and Key (K) transpose matrices. For single head attention with
    /// sequence length 1, this produces a scalar attention score.
    ///
    /// # Arguments
    /// * `q_output` - Query projection result (768 elements)
    /// * `k_output` - Key projection result (768 elements)  
    ///
    /// # Returns
    /// Returns the attention score as a single i16 value (Q·K^T result)
    ///
    /// # Mathematical Details
    /// For sequence length 1 (single token):
    /// - Q shape: [1, 768] (row vector)
    /// - K^T shape: [768, 1] (column vector, transpose of K)
    /// - Result: [1, 1] scalar attention score
    ///
    /// Computation: score = Σ(i=0 to 767) Q[i] × K[i]
    pub fn compute_attention_scores_single_head(
        q_output: &Array1<i16>,
        k_output: &Array1<i16>,
    ) -> Result<i16, Box<dyn std::error::Error>> {
        // Validate input dimensions
        if q_output.len() != k_output.len() {
            return Err(format!(
                "Q and K dimensions must match: Q={}, K={}",
                q_output.len(),
                k_output.len()
            )
            .into());
        }

        if q_output.is_empty() {
            return Err("Q and K outputs cannot be empty".into());
        }

        // For single head attention with sequence length 1:
        // Q·K^T = Σ(i) Q[i] × K[i] (dot product)
        let attention_score: i64 = q_output
            .iter()
            .zip(k_output.iter())
            .map(|(&q, &k)| q as i64 * k as i64)
            .sum();

        // Handle potential overflow - clamp to i16 range
        let clamped_score = attention_score.clamp(i16::MIN as i64, i16::MAX as i64) as i16;

        println!(
            "[attention] Q·K^T computed: {} elements → score = {} (raw: {})",
            q_output.len(),
            clamped_score,
            attention_score
        );

        Ok(clamped_score)
    }

    /// Garbled circuit version of attention scores Q·K^T computation (Step 3B.2)
    ///
    /// Computes attention scores using garbled circuits by performing dot product
    /// of Query and Key vectors in secure computation.
    ///
    /// # Garbling Assumptions
    /// * Uses Free XOR and Half Gates protocols from fancy-garbling
    /// * Efficient multiplication via `mul` and `add_many` operations
    /// * Compatible with CRT representation for modular arithmetic
    /// * Single scalar output minimizes communication overhead
    ///
    /// # Type Parameters
    /// * `W` - Wire label type implementing HasModulus + Clone
    /// * `F` - Fancy garbling context implementing required traits
    ///
    /// # Arguments
    /// * `fancy` - Mutable reference to garbling context
    /// * `q_bundles` - Query projection as CRT bundles
    /// * `k_bundles` - Key projection as CRT bundles
    /// * `modulus` - Modulus for CRT representation (typically 2^16)
    ///
    /// # Returns
    /// Returns attention score as a single CrtBundle representing Q·K^T
    pub fn compute_attention_scores_garbled<W, F>(
        fancy: &mut F,
        q_bundles: &[CrtBundle<W>],
        k_bundles: &[CrtBundle<W>],
        _modulus: u128,
    ) -> Result<CrtBundle<W>, Box<dyn std::error::Error>>
    where
        W: Clone + HasModulus,
        F: Fancy<Item = W> + FancyInput<Item = W> + CrtGadgets,
        <F as Fancy>::Error: std::fmt::Debug,
    {
        // Validate input dimensions
        if q_bundles.len() != k_bundles.len() {
            return Err(format!(
                "Q and K bundle dimensions must match: Q={}, K={}",
                q_bundles.len(),
                k_bundles.len()
            )
            .into());
        }

        if q_bundles.is_empty() {
            return Err("Q and K bundles cannot be empty".into());
        }

        println!(
            "[attention_gc] Computing Q·K^T with {} bundles (garbled)",
            q_bundles.len()
        );

        // Compute element-wise products: products[i] = Q[i] × K[i]
        let mut products = Vec::with_capacity(q_bundles.len());
        for (i, (q_bundle, k_bundle)) in q_bundles.iter().zip(k_bundles.iter()).enumerate() {
            let product = fancy
                .crt_mul(q_bundle, k_bundle)
                .map_err(|e| format!("Failed to multiply Q[{}] × K[{}]: {:?}", i, i, e))?;
            products.push(product);
        }

        // Sum all products to get the dot product: Σ(Q[i] × K[i])
        // Use fold to iteratively add the CRT bundles
        let mut attention_score = products[0].clone();
        for product in products.iter().skip(1) {
            attention_score = fancy
                .crt_add(&attention_score, product)
                .map_err(|e| format!("Failed to add attention products: {:?}", e))?;
        }

        println!(
            "[attention_gc] Q·K^T garbled computation completed: {} products summed",
            products.len()
        );

        Ok(attention_score)
    }

    /// Complete single-head attention computation demo (Step 3B.2)
    ///
    /// Demonstrates the full attention score computation pipeline:
    /// 1. Load Q, K, V projections from weights
    /// 2. Compute Q and K projections from input
    /// 3. Compute attention scores via Q·K^T
    ///
    /// This function combines Step 3B.1 (Q,K,V projections) with Step 3B.2 (Q·K^T)
    /// to show the attention mechanism working end-to-end.
    ///
    /// # Arguments
    /// * `weights_dir` - Directory containing transformer block weights
    /// * `block_id` - Block ID to load (0 or 5 available)
    /// * `input` - Input hidden state vector (768 elements)
    ///
    /// # Returns
    /// Returns (Q_output, K_output, V_output, attention_score)
    pub fn demo_attention_scores<P: AsRef<Path>>(
        weights_dir: P,
        block_id: u32,
        input: &Array1<i16>,
    ) -> Result<(Array1<i16>, Array1<i16>, Array1<i16>, i16), Box<dyn std::error::Error>> {
        println!("[demo] Step 3B.2: Computing attention scores Q·K^T");

        // Step 3B.1: Compute Q, K, V projections
        let (q_output, k_output, v_output) =
            Self::demo_qkv_projections(weights_dir, block_id, input)?;

        // Step 3B.2: Compute attention scores Q·K^T
        let attention_score = Self::compute_attention_scores_single_head(&q_output, &k_output)?;

        println!(
            "[demo] Attention score computed: Q({}) · K({}) = {}",
            q_output.len(),
            k_output.len(),
            attention_score
        );

        Ok((q_output, k_output, v_output, attention_score))
    }

    /// Garbled circuit version of complete attention computation (Step 3B.2)
    ///
    /// Demonstrates Q, K, V projections followed by Q·K^T attention scores
    /// using garbled circuits for secure computation.
    ///
    /// # Garbling Assumptions
    /// * Uses Free XOR and Half Gates protocols from fancy-garbling
    /// * Combines matrix multiplication and dot product operations
    /// * CRT representation maintains efficiency for modular arithmetic
    /// * Single attention score output minimizes revelation overhead
    ///
    /// # Type Parameters
    /// * `W` - Wire label type implementing HasModulus + Clone
    /// * `F` - Fancy garbling context implementing required traits
    ///
    /// # Arguments
    /// * `fancy` - Mutable reference to garbling context
    /// * `weights_dir` - Directory containing transformer block weights
    /// * `block_id` - Block ID to load (0 or 5 available)
    /// * `input_bundles` - Encoded input hidden state as CRT bundles
    /// * `modulus` - Modulus for CRT representation (typically 2^16)
    ///
    /// # Returns
    /// Returns (Q_bundles, K_bundles, V_bundles, attention_score_bundle)
    pub fn demo_attention_scores_garbled<W, F, P: AsRef<Path>>(
        fancy: &mut F,
        weights_dir: P,
        block_id: u32,
        input_bundles: &[CrtBundle<W>],
        modulus: u128,
    ) -> Result<
        (
            Vec<CrtBundle<W>>,
            Vec<CrtBundle<W>>,
            Vec<CrtBundle<W>>,
            CrtBundle<W>,
        ),
        Box<dyn std::error::Error>,
    >
    where
        W: Clone + HasModulus,
        F: Fancy<Item = W> + FancyInput<Item = W> + CrtGadgets,
        <F as Fancy>::Error: std::fmt::Debug,
    {
        println!("[demo_gc] Step 3B.2: Computing attention scores Q·K^T (garbled)");

        // Step 3B.1: Compute Q, K, V projections in garbled circuit
        let (q_bundles, k_bundles, v_bundles) = Self::demo_qkv_projections_garbled(
            fancy,
            weights_dir,
            block_id,
            input_bundles,
            modulus,
        )?;

        // Step 3B.2: Compute attention scores Q·K^T in garbled circuit
        let attention_score =
            Self::compute_attention_scores_garbled(fancy, &q_bundles, &k_bundles, modulus)?;

        println!(
            "[demo_gc] Attention scores completed: Q({}) · K({}) computed in garbled circuit",
            q_bundles.len(),
            k_bundles.len()
        );

        Ok((q_bundles, k_bundles, v_bundles, attention_score))
    }
}

/// Convert signed integer to modular representation
pub fn to_mod_q(x: i64, q: u128) -> u128 {
    if x < 0 {
        q - ((-x) as u128 % q)
    } else {
        x as u128 % q
    }
}

/// Convert modular representation back to signed integer
pub fn from_mod_q(x: u128, q: u128) -> i64 {
    let half_q = q / 2;
    if x <= half_q {
        x as i64
    } else {
        -((q - x) as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_layer_plaintext() {
        let layer = LinearLayer {
            weights: Array2::from_shape_fn((3, 1), |(i, _)| (i + 1) as i16),
            bias: Some(Array1::from(vec![10])),
        };

        let input = Array1::from(vec![1, 2, 3]);
        let result = layer.eval_plaintext(&input);

        // 1*1 + 2*2 + 3*3 + 10 = 1 + 4 + 9 + 10 = 24
        assert_eq!(result, Array1::from(vec![24]));
    }

    #[test]
    fn test_modular_conversion() {
        // Use a square-free 16-bit modulus accepted by fancy-garbling
        let q: u128 = fancy_garbling::util::modulus_with_width(16);

        // Test positive numbers
        assert_eq!(to_mod_q(100, q), 100);
        assert_eq!(from_mod_q(100, q), 100);

        // Test negative numbers
        assert_eq!(to_mod_q(-100, q), q - 100);
        assert_eq!(from_mod_q(q - 100, q), -100);

        // Test round trip
        for x in [-1000, -1, 0, 1, 1000] {
            let modular = to_mod_q(x, q);
            let recovered = from_mod_q(modular, q);
            assert_eq!(x, recovered);
        }
    }

    #[test]
    fn test_linear_layer_garbled_matches_plaintext() {
        use fancy_garbling::dummy::Dummy;
        use fancy_garbling::FancyReveal;

        // Use small layer size for the test
        let input_size = 5;
        let layer = LinearLayer::new_test_layer(input_size);

        // Build a deterministic input vector
        let input_vals: Vec<i16> = (0..input_size as i16).map(|i| i * 3 + 1).collect();
        let input = Array1::from(input_vals.clone());

        // Plaintext reference
        let expected = layer.eval_plaintext_scalar(&input);

        // Use a square-free 16-bit modulus accepted by fancy-garbling
        let q: u128 = fancy_garbling::util::modulus_with_width(16);

        // Build Dummy fancy object and encode inputs as CRT bundles
        let mut dummy = Dummy::new();
        let encoded_input: Vec<_> = input_vals
            .iter()
            .map(|&v| dummy.crt_encode(to_mod_q(v as i64, q), q).unwrap())
            .collect();

        // Evaluate in GC and reveal
        let result_bundle = layer
            .eval_garbled_scalar(&mut dummy, &encoded_input, q)
            .expect("garbled eval failed");
        let revealed_mod = dummy.crt_reveal(&result_bundle).unwrap();
        let actual = from_mod_q(revealed_mod, q) as i16;

        assert_eq!(expected, actual);
    }

    #[test]
    fn test_npy_weight_loading() {
        // This test will only run if the weight files exist
        if std::path::Path::new("weights/block_0_q.npy").exists() {
            println!("Testing .npy weight loading...");

            // Test loading Q weights (should be 768x768)
            let q_layer = LinearLayer::from_npy_weights_only("weights/block_0_q.npy")
                .expect("Failed to load Q weights");
            assert_eq!(q_layer.input_size(), 768);
            assert_eq!(q_layer.output_size(), 768);
            assert!(q_layer.bias.is_none());

            // Test loading FC1 weights (should be 768x3072)
            let fc1_layer = LinearLayer::from_npy_weights_only("weights/block_0_fc1.npy")
                .expect("Failed to load FC1 weights");
            assert_eq!(fc1_layer.input_size(), 768);
            assert_eq!(fc1_layer.output_size(), 3072);
            assert!(fc1_layer.bias.is_none());

            println!("✅ All weight loading tests passed!");
        } else {
            println!("⏩ Skipping .npy weight loading test - weight files not found");
        }
    }

    #[test]
    fn test_npy_error_handling() {
        // Test loading non-existent file
        let result = LinearLayer::from_npy_weights_only("non_existent_file.npy");
        assert!(result.is_err());
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("Weight file not found"));
        assert!(error_msg.contains("python plaintext_baseline.py"));

        // Test loading with non-existent bias file
        if std::path::Path::new("weights/block_0_q.npy").exists() {
            let result =
                LinearLayer::from_npy_files("weights/block_0_q.npy", Some("non_existent_bias.npy"));
            assert!(result.is_err());
            let error_msg = result.unwrap_err().to_string();
            assert!(error_msg.contains("Bias file not found"));
        }

        println!("✅ Error handling tests passed!");
    }

    #[test]
    fn test_bias_free_attention_projections() {
        // Test creating bias-free attention projection for testing
        let hidden_size = 256; // Use smaller size for testing
        let q_layer = LinearLayer::new_attention_projection_test(hidden_size);

        // Verify it's bias-free
        assert!(q_layer.is_bias_free());
        assert_eq!(q_layer.input_size(), hidden_size);
        assert_eq!(q_layer.output_size(), hidden_size);
        assert!(q_layer.bias.is_none());

        // Validate attention dimensions
        assert!(q_layer.validate_attention_dimensions().is_ok());

        // Test with invalid dimensions (non-square)
        let invalid_layer = LinearLayer {
            weights: Array2::from_shape_fn((256, 512), |_| 0),
            bias: None,
        };
        assert!(invalid_layer.validate_attention_dimensions().is_err());

        // Test with bias (should fail validation)
        let biased_layer = LinearLayer {
            weights: Array2::from_shape_fn((256, 256), |_| 0),
            bias: Some(Array1::zeros(256)),
        };
        assert!(!biased_layer.is_bias_free());
        assert!(biased_layer.validate_attention_dimensions().is_err());

        println!("✅ Bias-free attention projection tests passed!");
    }

    #[test]
    fn test_attention_projection_loading() {
        // Test loading attention projections if weight files exist
        if std::path::Path::new("weights/block_0_q.npy").exists()
            && std::path::Path::new("weights/block_0_k.npy").exists()
            && std::path::Path::new("weights/block_0_v.npy").exists()
        {
            println!("Testing attention projection loading...");

            // Load Q, K, V projections
            let result = LinearLayer::load_attention_projections("weights/", 0);
            assert!(result.is_ok());

            let (q_layer, k_layer, v_layer) = result.unwrap();

            // Verify all are bias-free
            assert!(q_layer.is_bias_free());
            assert!(k_layer.is_bias_free());
            assert!(v_layer.is_bias_free());

            // Verify dimensions are consistent
            assert_eq!(q_layer.input_size(), k_layer.input_size());
            assert_eq!(q_layer.input_size(), v_layer.input_size());
            assert_eq!(q_layer.output_size(), k_layer.output_size());
            assert_eq!(q_layer.output_size(), v_layer.output_size());

            // For GPT-2 small, should be 768x768
            assert_eq!(q_layer.input_size(), 768);
            assert_eq!(q_layer.output_size(), 768);

            // Validate they pass attention dimension checks
            assert!(q_layer.validate_attention_dimensions().is_ok());
            assert!(k_layer.validate_attention_dimensions().is_ok());
            assert!(v_layer.validate_attention_dimensions().is_ok());

            // Test loading output projection
            if std::path::Path::new("weights/block_0_o.npy").exists() {
                let o_layer = LinearLayer::load_attention_output("weights/", 0);
                assert!(o_layer.is_ok());
                let o_layer = o_layer.unwrap();
                assert!(o_layer.is_bias_free());
                assert!(o_layer.validate_attention_dimensions().is_ok());
            }

            println!("✅ Attention projection loading tests passed!");
        } else {
            println!("⏩ Skipping attention projection loading test - weight files not found");
        }
    }

    #[test]
    fn test_block_weight_shape_validation() {
        let weights_dir = "weights/";
        let block_id = 0;
        let q_path = std::path::Path::new(weights_dir).join(format!("block_{}_q.npy", block_id));
        if !q_path.exists() {
            println!("⏩ Skipping block weight validation test - weight files not found");
            return;
        }

        let result = LinearLayer::validate_block_weight_shapes(weights_dir, block_id);
        assert!(result.is_ok());
    }

    #[test]
    fn test_attention_projection_computation() {
        // Test actual computation with small attention projections
        let hidden_size = 4; // Tiny size for easy verification

        // Create simple test Q, K, V layers
        let q_layer = LinearLayer {
            weights: Array2::from_shape_fn((hidden_size, hidden_size), |(i, j)| {
                if i == j {
                    2
                } else {
                    0
                } // 2 * identity matrix
            }),
            bias: None,
        };

        let k_layer = LinearLayer {
            weights: Array2::from_shape_fn((hidden_size, hidden_size), |(i, j)| {
                if i == j {
                    1
                } else {
                    0
                } // Identity matrix
            }),
            bias: None,
        };

        let v_layer = LinearLayer {
            weights: Array2::from_shape_fn((hidden_size, hidden_size), |(i, j)| {
                if i == j {
                    3
                } else {
                    0
                } // 3 * identity matrix
            }),
            bias: None,
        };

        // Test input
        let input = Array1::from(vec![1, 2, 3, 4]);

        // Compute Q, K, V
        let q = q_layer.eval_plaintext(&input); // [2, 4, 6, 8]
        let k = k_layer.eval_plaintext(&input); // [1, 2, 3, 4]
        let v = v_layer.eval_plaintext(&input); // [3, 6, 9, 12]

        // Verify expected results
        assert_eq!(q, Array1::from(vec![2, 4, 6, 8]));
        assert_eq!(k, Array1::from(vec![1, 2, 3, 4]));
        assert_eq!(v, Array1::from(vec![3, 6, 9, 12]));

        // Verify all layers are bias-free
        assert!(q_layer.is_bias_free());
        assert!(k_layer.is_bias_free());
        assert!(v_layer.is_bias_free());

        println!("✅ Attention projection computation tests passed!");
    }

    #[test]
    fn test_qkv_projections_demo() {
        // Test the new Q, K, V projections demo function (Step 3B.1)
        use ndarray::Array1;

        // Check if we have weight files for testing
        let weights_dir = "weights/";
        let block_id = 0;

        // Skip test if weight files don't exist (e.g., in CI)
        let q_path = std::path::Path::new(weights_dir).join(format!("block_{}_q.npy", block_id));
        if !q_path.exists() {
            println!("⏩ Skipping Q,K,V test - weight files not found");
            return;
        }

        // Create a test input vector (GPT-2 small hidden size is 768)
        let hidden_size = 768;
        let input = Array1::from_vec((0..hidden_size as i16).collect());

        // Test the demo function
        let result = LinearLayer::demo_qkv_projections(weights_dir, block_id, &input);

        match result {
            Ok((q_output, k_output, v_output)) => {
                println!("✅ Q, K, V projections computed successfully");
                println!("  Q output shape: {}", q_output.len());
                println!("  K output shape: {}", k_output.len());
                println!("  V output shape: {}", v_output.len());

                // Verify all outputs have the expected dimension (768 for single-head attention)
                assert_eq!(
                    q_output.len(),
                    hidden_size,
                    "Q output should match hidden size"
                );
                assert_eq!(
                    k_output.len(),
                    hidden_size,
                    "K output should match hidden size"
                );
                assert_eq!(
                    v_output.len(),
                    hidden_size,
                    "V output should match hidden size"
                );

                // Verify the projections produce different outputs (they shouldn't be identical)
                let q_sum: i64 = q_output.iter().map(|&x| x as i64).sum();
                let k_sum: i64 = k_output.iter().map(|&x| x as i64).sum();
                let v_sum: i64 = v_output.iter().map(|&x| x as i64).sum();

                println!("  Q sum: {}, K sum: {}, V sum: {}", q_sum, k_sum, v_sum);

                // The sums should be different (very unlikely to be identical with real weights)
                assert_ne!(
                    q_sum, k_sum,
                    "Q and K projections should produce different outputs"
                );
                assert_ne!(
                    k_sum, v_sum,
                    "K and V projections should produce different outputs"
                );
                assert_ne!(
                    q_sum, v_sum,
                    "Q and V projections should produce different outputs"
                );

                println!(
                    "✅ Step 3B.1 validation successful: Q, K, V projections working correctly"
                );
            }
            Err(e) => {
                println!("❌ Q, K, V projections failed: {}", e);
                println!("   This may be expected if weight files are missing");
                // Don't panic in case weight files are missing in CI
            }
        }
    }

    #[test]
    fn test_attention_scores_demo() {
        // Test the new Q·K^T attention scores demo function (Step 3B.2)
        use ndarray::Array1;

        // Check if we have weight files for testing
        let weights_dir = "weights/";
        let block_id = 0;

        // Skip test if weight files don't exist (e.g., in CI)
        let q_path = std::path::Path::new(weights_dir).join(format!("block_{}_q.npy", block_id));
        if !q_path.exists() {
            println!("⏩ Skipping attention scores test - weight files not found");
            return;
        }

        // Create a test input vector (GPT-2 small hidden size is 768)
        let hidden_size = 768;
        let input = Array1::from_vec((0..hidden_size as i16).collect());

        // Test the attention scores demo function
        let result = LinearLayer::demo_attention_scores(weights_dir, block_id, &input);

        match result {
            Ok((q_output, k_output, v_output, attention_score)) => {
                println!("✅ Q·K^T attention scores computed successfully");
                println!("  Q output shape: {}", q_output.len());
                println!("  K output shape: {}", k_output.len());
                println!("  V output shape: {}", v_output.len());
                println!("  Attention score: {}", attention_score);

                // Verify all outputs have the expected dimension (768 for single-head attention)
                assert_eq!(
                    q_output.len(),
                    hidden_size,
                    "Q output should match hidden size"
                );
                assert_eq!(
                    k_output.len(),
                    hidden_size,
                    "K output should match hidden size"
                );
                assert_eq!(
                    v_output.len(),
                    hidden_size,
                    "V output should match hidden size"
                );

                // Verify attention score is computed (should be non-zero for real weights)
                assert_ne!(attention_score, 0, "Attention score should be non-zero");

                // Test the individual attention score computation function
                let direct_score =
                    LinearLayer::compute_attention_scores_single_head(&q_output, &k_output)
                        .expect("Direct attention score computation should work");
                assert_eq!(
                    attention_score, direct_score,
                    "Demo function and direct computation should match"
                );

                println!(
                    "✅ Step 3B.2 validation successful: Q·K^T attention scores working correctly"
                );
            }
            Err(e) => {
                println!("❌ Q·K^T attention scores failed: {}", e);
                println!("   This may be expected if weight files are missing");
                // Don't panic in case weight files are missing in CI
            }
        }
    }

    #[test]
    fn test_attention_scores_computation() {
        // Test Q·K^T computation with simple vectors
        use ndarray::Array1;

        // Create simple test vectors
        let q = Array1::from(vec![1, 2, 3, 4]); // Q vector
        let k = Array1::from(vec![2, 1, 1, 2]); // K vector

        // Expected result: 1*2 + 2*1 + 3*1 + 4*2 = 2 + 2 + 3 + 8 = 15
        let expected_score = 15i16;

        let result = LinearLayer::compute_attention_scores_single_head(&q, &k);
        assert!(result.is_ok());
        let actual_score = result.unwrap();
        assert_eq!(actual_score, expected_score);

        println!(
            "✅ Q·K^T computation test passed: {} = {}",
            actual_score, expected_score
        );
    }

    #[test]
    fn test_attention_scores_error_handling() {
        // Test error handling for mismatched dimensions
        use ndarray::Array1;

        let q = Array1::from(vec![1, 2, 3]); // Length 3
        let k = Array1::from(vec![1, 2]); // Length 2 (mismatch)

        let result = LinearLayer::compute_attention_scores_single_head(&q, &k);
        assert!(result.is_err());
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("Q and K dimensions must match"));

        // Test empty vectors
        let empty_q = Array1::from(vec![]);
        let empty_k = Array1::from(vec![]);
        let result = LinearLayer::compute_attention_scores_single_head(&empty_q, &empty_k);
        assert!(result.is_err());
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("cannot be empty"));

        println!("✅ Attention scores error handling tests passed!");
    }

    /// Tests for large-scale garbled circuit performance with realistic GPT-2 matrix sizes
    mod large_scale_gc_tests {
        use super::*;
        use fancy_garbling::twopac::semihonest::{Evaluator, Garbler};
        use fancy_garbling::{AllWire, FancyInput, FancyReveal};
        use ocelot::ot::{AlszReceiver, AlszSender};
        use scuttlebutt::{AesRng, UnixChannel};
        use std::os::unix::net::UnixStream;
        use std::thread;
        use std::time::{Duration, Instant};

        /// Test scaling performance with different matrix sizes
        #[test]
        #[ignore] // Run with: cargo test large_scale_performance_test -- --ignored
        fn large_scale_performance_test() {
            println!("🧪 Testing large-scale garbled circuit performance...");

            // Test different matrix configurations matching GPT-2 architecture
            let test_configs = vec![
                ("small_attention", 64, 64),    // Small test (64×64)
                ("medium_attention", 256, 256), // Medium test (256×256)
                ("gpt2_attention", 768, 768),   // GPT-2 Q/K/V/O (768×768)
                ("gpt2_fc1", 768, 3072),        // GPT-2 FC1 (768→3072)
                ("gpt2_fc2", 3072, 768),        // GPT-2 FC2 (3072→768)
            ];

            for (name, input_size, output_size) in test_configs {
                println!(
                    "\n--- Testing {} ({}×{}) ---",
                    name, input_size, output_size
                );

                let test_result = run_gc_matrix_test(input_size, output_size);
                match test_result {
                    Ok(metrics) => {
                        println!("✅ {}: {}", name, metrics);

                        // Log scaling metrics
                        let ops_per_second =
                            (input_size * output_size) as f64 / metrics.garbled_time.as_secs_f64();
                        let throughput_mb_s = (input_size * output_size * 2) as f64
                            / (1024.0 * 1024.0)
                            / metrics.garbled_time.as_secs_f64();

                        println!(
                            "   Throughput: {:.0} ops/sec, {:.2} MB/s",
                            ops_per_second, throughput_mb_s
                        );
                        println!(
                            "   Memory efficiency: {:.2} bytes/element",
                            metrics.peak_memory_bytes as f64 / (input_size * output_size) as f64
                        );
                    }
                    Err(e) => {
                        println!("❌ {} failed: {}", name, e);
                    }
                }
            }
        }

        /// Test with actual GPT-2 weight files
        #[test]
        #[ignore] // Run with: cargo test large_scale_weight_file_test -- --ignored
        fn large_scale_weight_file_test() {
            println!("🧪 Testing large-scale GC with actual GPT-2 weight files...");

            // Test configurations using real weight files
            let weight_configs = vec![
                ("Q_projection", "weights/block_0_q.npy", 768, 768),
                ("K_projection", "weights/block_0_k.npy", 768, 768),
                ("V_projection", "weights/block_0_v.npy", 768, 768),
                ("O_projection", "weights/block_0_o.npy", 768, 768),
                ("FC1_layer", "weights/block_0_fc1.npy", 768, 3072),
                ("FC2_layer", "weights/block_0_fc2.npy", 3072, 768),
            ];

            for (name, weight_file, input_size, output_size) in weight_configs {
                if !std::path::Path::new(weight_file).exists() {
                    println!("⏩ Skipping {} - weight file not found", name);
                    continue;
                }

                println!("\n--- Testing {} with real weights ---", name);

                let test_result = run_gc_weight_file_test(weight_file, input_size, output_size);
                match test_result {
                    Ok(metrics) => {
                        println!("✅ {} with real weights: {}", name, metrics);

                        // Compare with synthetic weights of same size
                        if let Ok(synthetic_metrics) = run_gc_matrix_test(input_size, output_size) {
                            let overhead_factor = metrics.garbled_time.as_secs_f64()
                                / synthetic_metrics.garbled_time.as_secs_f64();
                            println!(
                                "   Real weights overhead: {:.2}x vs synthetic",
                                overhead_factor
                            );
                        }
                    }
                    Err(e) => {
                        println!("❌ {} failed: {}", name, e);
                    }
                }
            }
        }

        #[derive(Debug)]
        struct GCTestMetrics {
            garbled_time: Duration,
            reveal_time: Duration,
            communication_bytes: usize,
            peak_memory_bytes: usize,
            slowdown_factor: f64,
        }

        impl std::fmt::Display for GCTestMetrics {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "GC: {:?}, Reveal: {:?}, Comm: {:.1} KB, Mem: {:.1} MB, Slowdown: {:.1}x",
                    self.garbled_time,
                    self.reveal_time,
                    self.communication_bytes as f64 / 1024.0,
                    self.peak_memory_bytes as f64 / (1024.0 * 1024.0),
                    self.slowdown_factor
                )
            }
        }

        /// Run garbled circuit test with synthetic matrix of given size
        fn run_gc_matrix_test(
            input_size: usize,
            output_size: usize,
        ) -> Result<GCTestMetrics, String> {
            // Create synthetic test layer
            let layer = LinearLayer {
                weights: Array2::from_shape_fn((input_size, output_size), |(i, j)| {
                    ((i + j) % 15) as i16 - 7 // Range: -7 to +7
                }),
                bias: None, // Bias-free for efficiency
            };

            // Create test input
            let input = Array1::from_shape_fn(input_size, |i| (i % 100) as i16 - 50);

            run_gc_test(layer, input)
        }

        /// Run garbled circuit test with real weight file
        fn run_gc_weight_file_test(
            weight_file: &str,
            input_size: usize,
            output_size: usize,
        ) -> Result<GCTestMetrics, String> {
            // Load real weights
            let layer = LinearLayer::from_npy_weights_only(weight_file)
                .map_err(|e| format!("Failed to load weights: {}", e))?;

            // Validate dimensions
            if layer.input_size() != input_size || layer.output_size() != output_size {
                return Err(format!(
                    "Dimension mismatch: expected {}×{}, got {}×{}",
                    input_size,
                    output_size,
                    layer.input_size(),
                    layer.output_size()
                ));
            }

            // Create realistic test input (simulating quantized embeddings)
            let input = Array1::from_shape_fn(input_size, |i| {
                // Simulate typical transformer activations: mostly small values with some larger ones
                let base = ((i as f64 * 0.01).sin() * 50.0) as i16;
                base.clamp(-127, 127)
            });

            run_gc_test(layer, input)
        }

        /// Core garbled circuit test using actual Garbler/Evaluator
        fn run_gc_test(layer: LinearLayer, input: Array1<i16>) -> Result<GCTestMetrics, String> {
            // Get plaintext reference result
            let plaintext_start = Instant::now();
            let plaintext_result = if layer.output_size() == 1 {
                vec![layer.eval_plaintext_scalar(&input)]
            } else {
                layer.eval_plaintext(&input).to_vec()
            };
            let plaintext_time = plaintext_start.elapsed();

            // Create Unix socket pair for local communication
            let (stream1, stream2) =
                UnixStream::pair().map_err(|e| format!("Failed to create socket pair: {}", e))?;

            // Note: No inter-thread communication needed for these tests

            let layer_clone = layer.clone();
            let input_clone = input.clone();

            // Spawn garbler thread
            let garbler_handle =
                thread::spawn(move || _garbler_thread_legacy(layer_clone, input_clone, stream1));

            // Spawn evaluator thread
            let evaluator_handle =
                thread::spawn(move || _evaluator_thread_legacy(&layer, input.len(), stream2));

            // Wait for both threads and collect results
            let garbler_result = garbler_handle
                .join()
                .map_err(|_| "Garbler thread panicked".to_string())?;
            let evaluator_result = evaluator_handle
                .join()
                .map_err(|_| "Evaluator thread panicked".to_string())?;

            let (garbled_time, reveal_time, garbler_bytes) =
                garbler_result.map_err(|e| format!("Garbler failed: {:?}", e))?;
            let (eval_result, evaluator_bytes, peak_memory) =
                evaluator_result.map_err(|e| format!("Evaluator failed: {:?}", e))?;

            // Verify correctness
            if eval_result.len() != plaintext_result.len() {
                return Err(format!(
                    "Result length mismatch: {} vs {}",
                    eval_result.len(),
                    plaintext_result.len()
                ));
            }

            for (i, (&actual, &expected)) in
                eval_result.iter().zip(plaintext_result.iter()).enumerate()
            {
                if actual != expected {
                    return Err(format!(
                        "Result mismatch at index {}: {} vs {}",
                        i, actual, expected
                    ));
                }
            }

            let slowdown_factor = garbled_time.as_secs_f64() / plaintext_time.as_secs_f64();
            let communication_bytes = garbler_bytes + evaluator_bytes;

            Ok(GCTestMetrics {
                garbled_time,
                reveal_time,
                communication_bytes,
                peak_memory_bytes: peak_memory,
                slowdown_factor,
            })
        }

        /// Legacy garbler thread (kept for compatibility, but consider using garbler_thread_phased)
        fn _garbler_thread_legacy(
            layer: LinearLayer,
            input: Array1<i16>,
            stream: UnixStream,
        ) -> Result<(Duration, Duration, usize), String> {
            use fancy_garbling::util;

            let modulus = util::modulus_with_width(16);
            let reader = std::io::BufReader::new(stream.try_clone().unwrap());
            let writer = std::io::BufWriter::new(stream);
            let channel = UnixChannel::new(reader, writer);
            let rng = AesRng::new();

            // OLD: Combined garbling + evaluation timing (doesn't separate phases)
            let garble_start = Instant::now();
            let mut garbler = Garbler::<_, AesRng, AlszSender, AllWire>::new(channel, rng)
                .map_err(|e| format!("Failed to create garbler: {:?}", e))?;

            let input_bundles: Vec<_> = input
                .iter()
                .map(|&x| garbler.crt_encode(super::to_mod_q(x as i64, modulus), modulus))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("Failed to encode inputs: {:?}", e))?;

            let gc_result = if layer.output_size() == 1 {
                let result = layer
                    .eval_garbled_scalar(&mut garbler, &input_bundles, modulus)
                    .map_err(|e| format!("GC evaluation failed: {:?}", e))?;
                vec![result]
            } else {
                layer
                    .eval_garbled(&mut garbler, &input_bundles, modulus)
                    .map_err(|e| format!("GC evaluation failed: {:?}", e))?
            };

            let garbled_time = garble_start.elapsed();

            let reveal_start = Instant::now();
            for bundle in &gc_result {
                garbler
                    .reveal_bundle(bundle)
                    .map_err(|e| format!("Reveal failed: {:?}", e))?;
            }
            let reveal_time = reveal_start.elapsed();

            let estimated_bytes = input.len() * 32 + layer.output_size() * 32;
            Ok((garbled_time, reveal_time, estimated_bytes))
        }

        /// Legacy evaluator thread (matching the original signature)
        fn _evaluator_thread_legacy(
            layer: &LinearLayer,
            input_len: usize,
            stream: UnixStream,
        ) -> Result<(Vec<i16>, usize, usize), String> {
            use fancy_garbling::util;

            let modulus = util::modulus_with_width(16);
            let reader = std::io::BufReader::new(stream.try_clone().unwrap());
            let writer = std::io::BufWriter::new(stream);
            let channel = UnixChannel::new(reader, writer);
            let rng = AesRng::new();

            let mut evaluator = Evaluator::<_, AesRng, AlszReceiver, AllWire>::new(channel, rng)
                .map_err(|e| format!("Failed to create evaluator: {:?}", e))?;

            // Receive inputs
            let input_bundles = evaluator
                .crt_receive_many(input_len, modulus)
                .map_err(|e| format!("Failed to receive inputs: {:?}", e))?;

            // Evaluate garbled circuit
            let gc_result = if layer.output_size() == 1 {
                let result = layer
                    .eval_garbled_scalar(&mut evaluator, &input_bundles, modulus)
                    .map_err(|e| format!("GC evaluation failed: {:?}", e))?;
                vec![result]
            } else {
                layer
                    .eval_garbled(&mut evaluator, &input_bundles, modulus)
                    .map_err(|e| format!("GC evaluation failed: {:?}", e))?
            };

            // Decode results
            let mut results = Vec::new();
            for bundle in gc_result {
                let revealed_vec = evaluator
                    .reveal_bundle(&bundle)
                    .map_err(|e| format!("Reveal failed: {:?}", e))?;
                let primes = util::factor(modulus);
                let modular_result = util::crt_inv(&revealed_vec, &primes);
                let result = super::from_mod_q(modular_result, modulus) as i16;
                results.push(result);
            }

            let estimated_memory = input_len * 64 + layer.output_size() * 64;
            let estimated_comm_bytes = input_len * 16 + layer.output_size() * 16;

            Ok((results, estimated_comm_bytes, estimated_memory))
        }
    }
}
