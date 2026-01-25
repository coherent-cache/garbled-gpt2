# Accuracy Summary

Prompt: `The quick brown fox`
Block: 0

## int8
- Q projection: mse=1.828862e-04, top1_mismatch=0
- K projection: mse=3.623178e-04, top1_mismatch=0
- V projection: mse=1.833939e-05, top1_mismatch=0
- Attention score: mse=2.785009e-04, top1_mismatch=0
- Attention output: mse=1.833939e-05, top1_mismatch=0
- MLP output: mse=1.038297e+01, top1_mismatch=0
- Block output: mse=1.071765e-02, top1_mismatch=0
- LM head logits: mse=1.558720e-04, top1_mismatch=0

## int4
- Q projection: mse=6.537812e-02, top1_mismatch=0
- K projection: mse=1.257330e-01, top1_mismatch=0
- V projection: mse=6.352879e-03, top1_mismatch=0
- Attention score: mse=3.461192e-02, top1_mismatch=0
- Attention output: mse=6.352879e-03, top1_mismatch=0
- MLP output: mse=8.298734e+02, top1_mismatch=1
- Block output: mse=1.337037e+00, top1_mismatch=1
- LM head logits: mse=7.748269e-02, top1_mismatch=1
