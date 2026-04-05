# Oscillator Convolution (Phase-Based Matching)

This project encodes images as **phase fields** and performs **template matching** using phase-driven texture features. The current pipeline builds filters from a clean template image (`clean-cat`) and applies them to a target image (`walking-cat`). The heavy feature extraction runs on GPU via Burn + WGPU.

## Pipeline Overview (Stages)

1. **Phase Encoding**
   - Convert grayscale intensity to phase:
     - `I in [0,1] -> φ = 2π * I`
   - This yields a phase field `φ(x, y)` for each image.

2. **Feature Extraction (GPU)**
   - Build texture features from phase using:
     - **Local contrast normalization**: `φ' = (φ - mean_local) / std_local`
     - **Gradient magnitude** `|∇φ'|`
     - **Local variance** `Var(φ')`
   - Normalize each feature to `[0,1]` and combine:
     - `feature = 0.5 * grad_norm + 0.5 * var_norm`
   - Run at multiple scales and take the max across scales.

3. **Template-Driven Filtering**
   - Build a **template feature map** from `clean-cat`.
   - Build a **target feature map** from `walking-cat`.
   - Normalize both maps to zero-mean / unit-std before matching.

4. **Attention / Matching (Shift-Invariant)**
   - Slide the template feature map over the image feature map using **2D convolution**.
   - The maximum response gives the best match location.
   - Score is compared against a threshold:
     - `threshold = mean + 2 * std` of the response map

5. **Decision**
   - If `max_score >= threshold` → cat detected.
   - Also prints `max_pos = (x, y)` of best match.

## Filters and How They Are Built

### Phase Feature Filters (Template-Driven)
- The **filters are not learned**; they are derived from `clean-cat`.
- We compute the template’s phase-based texture feature map and use it as a **matching kernel**.
- This kernel is applied to the target feature map via convolution.

### What the Filter Captures
- **Phase gradient** emphasizes edges and structure.
- **Local phase variance** captures texture richness.
- **Multi-scale max** provides scale robustness.

## Complex Operations (Conceptual)

Phase is interpreted as a complex field:

```
A(x,y) = exp(i * φ(x,y)) = cos(φ) + i sin(φ)
```

In earlier iterations, interference used:

```
A * conj(B) = exp(iφ) * exp(-iψ)
```

The current matching pipeline does **not** use complex multiplication directly; it uses **phase-derived texture features** instead. Complex representation is still the conceptual basis for phase encoding.

## Usage

```bash
cargo run --release -- \
  --image /path/to/walking-cat.jpeg \
  --template /path/to/clean-cat.jpeg
```

Example output:
```
Recognition: cat detected (score=0.2375, threshold=0.2121, max_pos=(22, 20))
```

## Files

- `src/phase.rs` — phase encoding from images
- `src/features.rs` — GPU feature extraction and matching
- `src/main.rs` — pipeline wiring and decision logic
- `src/args.rs` — CLI arguments
