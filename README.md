# DSpark log-SNR verification checkpoint

Public, synthetic PyTorch checkpoint for verifying the DSpark log-SNR tensor
handling in [llama.cpp PR #30657](https://github.com/ggml-org/llama.cpp/pull/30657).

This is **not a trained model** and is not intended for inference. It contains
the tensor names, shapes, dtypes, and metadata needed to verify that a converter
or loader accepts the `log_snr_*` keys.

## Contents

- `pytorch_model.bin` — PyTorch state dict, 29 F32 tensors, deterministic random weights
- `config.json` — matching DFlash/DSpark dimensions and log-SNR metadata

## Required keys

```text
log_snr_fc1.weight  [32, 128]
log_snr_fc1.bias    [32]
log_snr_fc2.weight  [32, 32]
log_snr_fc2.bias    [32]
```

Additional tensors mirror the tiny DFlash draft layout used by the synthetic
GGUF fixture: `fc.weight`, norms, two blocks, and the rank-8 Markov head
(`markov_w1.weight`, `markov_w2.weight`).

## Metadata

```json
{
  "target_layers": [0, 1],
  "log_snr_conditioning": true,
  "min_log_snr": -9.0,
  "max_log_snr": 9.0
}
```

## Load

```python
import torch

state = torch.load("pytorch_model.bin", map_location="cpu")
print(len(state))
print([k for k in state if k.startswith("log_snr_")])
```
