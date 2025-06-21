# LinearLayer Weight Loading Demo

This document demonstrates how to use the new `.npy` weight loading functionality in the `LinearLayer` struct.

## Prerequisites

1. Generate transformer block weights using the Python script:

```bash
python plaintext_baseline.py --dump-block-weights --block-id 0 --out-dir weights/
```

## Loading Weight Files

### 1. Bias-free Linear Layer (Q/K/V projections)

```rust
use garbled_gpt2::LinearLayer;

// Load Query projection weights for transformer block 0
let q_layer = LinearLayer::from_npy_weights_only("weights/block_0_q.npy")?;
println!("Q layer: {} x {}", q_layer.input_size(), q_layer.output_size());

// Load Key projection weights
let k_layer = LinearLayer::from_npy_weights_only("weights/block_0_k.npy")?;

// Load Value projection weights
let v_layer = LinearLayer::from_npy_weights_only("weights/block_0_v.npy")?;
```

### 2. Load Q/K/V Projections Together (NEW in 3A.2)

```rust
// Load all attention projections for a transformer block at once
let (q_layer, k_layer, v_layer) = LinearLayer::load_attention_projections("weights/", 0)?;

// All are bias-free and validated for consistent dimensions
assert!(q_layer.is_bias_free());
assert!(k_layer.is_bias_free());
assert!(v_layer.is_bias_free());

// Verify they pass attention validation
q_layer.validate_attention_dimensions()?;
k_layer.validate_attention_dimensions()?;
v_layer.validate_attention_dimensions()?;

// Load the output projection O
let o_layer = LinearLayer::load_attention_output("weights/", 0)?;
```

### 3. Linear Layer with Optional Bias

```rust
// Load weights and bias separately (if bias file exists)
let layer_with_bias = LinearLayer::from_npy_files(
    "weights/block_0_fc1.npy",
    Some("weights/block_0_fc1_bias.npy")  // Optional bias file
)?;

// Load weights only (no bias)
let layer_no_bias = LinearLayer::from_npy_files(
    "weights/block_0_fc1.npy",
    None
)?;
```

## Testing with Synthetic Weights

```rust
// Create test attention projections for development
let hidden_size = 768;
let q_test = LinearLayer::new_attention_projection_test(hidden_size);
let k_test = LinearLayer::new_attention_projection_test(hidden_size);
let v_test = LinearLayer::new_attention_projection_test(hidden_size);

// All are bias-free by design
assert!(q_test.is_bias_free());
assert!(k_test.is_bias_free());
assert!(v_test.is_bias_free());
```

## Usage Example

```rust
use ndarray::Array1;

// Load FC1 weights (768 -> 3072 transformation)
let fc1_layer = LinearLayer::from_npy_weights_only("weights/block_0_fc1.npy")?;

// Create test input (768 elements)
let input = Array1::from(vec![100i16; 768]);

// Plaintext evaluation
let output = fc1_layer.eval_plaintext(&input);
println!("Output shape: {}", output.len()); // Should be 3072

// Garbled circuit evaluation (example with dummy garbler)
use fancy_garbling::dummy::Dummy;
let mut dummy = Dummy::new();
let modulus = fancy_garbling::util::modulus_with_width(16);

let encoded_input: Vec<_> = input.iter()
    .map(|&v| dummy.crt_encode(garbled_gpt2::to_mod_q(v as i64, modulus), modulus).unwrap())
    .collect();

let garbled_output = fc1_layer.eval_garbled(&mut dummy, &encoded_input, modulus)?;

// Reveal and verify results match
for (i, bundle) in garbled_output.iter().enumerate() {
    let revealed = dummy.crt_decode(bundle, modulus).unwrap();
    let expected = garbled_gpt2::from_mod_q(revealed, modulus);
    assert_eq!(expected, output[i] as i64);
}
```

## Attention Computation Example (NEW in 3A.2)

```rust
use ndarray::Array1;

// Load complete attention components for block 0
let (q_layer, k_layer, v_layer) = LinearLayer::load_attention_projections("weights/", 0)?;
let o_layer = LinearLayer::load_attention_output("weights/", 0)?;

// Input sequence (single token for demo)
let hidden_state = Array1::from(vec![50i16; 768]);  // Hidden size 768

// Compute Q, K, V projections
let q = q_layer.eval_plaintext(&hidden_state);  // Query
let k = k_layer.eval_plaintext(&hidden_state);  // Key
let v = v_layer.eval_plaintext(&hidden_state);  // Value

println!("Q: {} elements", q.len());  // 768
println!("K: {} elements", k.len());  // 768
println!("V: {} elements", v.len());  // 768

// For actual attention, you would:
// 1. Compute attention scores: Q·K^T
// 2. Apply softmax (or approximation)
// 3. Apply attention to values: attention_weights·V
// 4. Project through output: O·(attention_output)

// Apply output projection to the value vector (simplified)
let attention_output = o_layer.eval_plaintext(&v);
println!("Attention output: {} elements", attention_output.len());  // 768
```

## Error Handling

```rust
// The bias-free loading provides clear error messages
match LinearLayer::load_attention_projections("weights/", 99) {
    Ok((q, k, v)) => println!("Loaded Q/K/V successfully"),
    Err(e) => {
        println!("Failed to load attention projections: {}", e);
        // Error will indicate which specific file failed and provide guidance
    }
}

// Dimension validation catches common issues
let layer = LinearLayer::from_npy_weights_only("weights/block_0_fc1.npy")?;
match layer.validate_attention_dimensions() {
    Ok(()) => println!("Valid attention projection"),
    Err(msg) => println!("Invalid for attention: {}", msg),
    // Will fail for FC layers since they're not square (768x3072)
}
```

## Performance Notes

- Bias-free layers have slightly better performance in garbled circuits
- Q/K/V projections are typically the same size (hidden_size × hidden_size)
- All methods are compatible with fancy-garbling's Half Gates protocol
- CRT representation optimizes arithmetic operations

## Available Weight Files

When you run the Python weight extraction, the following files are created:

- `block_{id}_q.npy` - Query projection (768×768)
- `block_{id}_k.npy` - Key projection (768×768)
- `block_{id}_v.npy` - Value projection (768×768)
- `block_{id}_o.npy` - Output projection (768×768)
- `block_{id}_fc1.npy` - First feed-forward layer (768×3072)
- `block_{id}_fc2.npy` - Second feed-forward layer (3072×768)

All matrices are quantized to 16-bit signed integers using Q8.8 fixed-point format.
