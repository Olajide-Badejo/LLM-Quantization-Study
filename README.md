# LLM Quantization Study

[![ci](https://github.com/Olajide-Badejo/LLM-Quantization-Study/actions/workflows/ci.yml/badge.svg)](https://github.com/Olajide-Badejo/LLM-Quantization-Study/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**What int8 and int4 weights do to the quality, speed, memory and size of a small
language model on one consumer GPU, and which layers pay for it.**

## Questions

1. How much quality does SmolLM2-360M lose with int8 and int4 weights?
2. Does a smaller model also decode faster, or does the extra work of unpacking the
   weights cancel the gain? Does the answer change with batch size?
3. Which of the seven linear layers in a decoder block is most sensitive to int4?

## What I found

1. **int8 costs almost nothing in quality, int4 costs a lot.** Perplexity goes from
   13.018 to 13.038 with int8 (0.15% worse) and to 14.910 with int4 (14.5% worse).
   Two runs gave exactly the same perplexity, so even the small int8 change is not
   noise.
2. **Smaller weights did not decode faster. Both quantized versions were slower at
   every batch size.** At batch 1, int8 decodes 36.0 tokens/s and int4 39.2, against
   55.7 for bf16, even though their weights take 43% and 57% less memory. At batch
   32 they are still 33% and 27% slower. The profile shows why. In an 18 ms bf16
   step the GPU runs kernels for only 3.5 ms and spends the rest waiting for the
   CPU. Reading all 724 MB of weights at the card's rated 672 GB/s would take about
   1.1 ms, so smaller weights can only save a small part of the step. int4 does cut
   the GPU time, to 2.8 ms, but adds 9.0 ms of waiting. int8 adds 6.6 ms of
   waiting and 2.4 ms of GPU time. Converting its weights back to bf16 before every
   multiply takes 2.7 ms per step on its own. The extra waiting comes to about
   30 µs per quantized layer for int8 and 40 µs for int4, while int4 launches only
   one extra kernel per layer and bf16 waits about 11 µs per kernel on average. My
   guess is that most of it is the Python code torchao runs to route each call
   through its quantized weight types, but I did not measure that part directly.
3. **`down_proj` hurts the most in total, `v_proj` hurts the most for its size.**
   Quantizing only `down_proj` adds 0.80 to the perplexity, 42% of what full int4
   adds. `v_proj` is eight times smaller than `gate_proj` but adds twice as much
   (0.33 against 0.15), which makes it the most sensitive layer per parameter by a
   factor of three. `k_proj`, the same size as `v_proj`, adds only 0.05. The seven
   changes add up to 1.78, close to the 1.89 from quantizing everything at once.

## Results

### Quality, speed and memory

<!-- compare -->
| Weights | Perplexity | Decode tok/s (IQR) | Weights on GPU | Peak | On disk |
| --- | --- | --- | --- | --- | --- |
| bf16 | 13.018 | 55.7 (1.4) | 724 MB | 790 MB | 724 MB |
| int8 | 13.038 | 36.0 (2.7) | 410 MB | 467 MB | 411 MB |
| int4 | 14.910 | 39.2 (0.5) | 311 MB | 376 MB | 311 MB |
<!-- /compare -->

### Speed against batch size

<!-- batch -->
| Decode tok/s (IQR) | batch 1 | batch 8 | batch 32 |
| --- | --- | --- | --- |
| bf16 | 57 (2) | 450 (15) | 1781 (43) |
| int8 | 38 (2) | 307 (2) | 1200 (26) |
| int4 | 40 (2) | 325 (9) | 1293 (38) |
<!-- /batch -->

### Where a decode step goes

<!-- profile -->
| Weights | Time per step | GPU busy | GPU idle | Kernels per step |
| --- | --- | --- | --- | --- |
| bf16 | 18.3 ms | 3.5 ms | 14.8 ms | 1302 |
| int8 | 27.3 ms | 5.9 ms | 21.5 ms | 1974 |
| int4 | 26.6 ms | 2.8 ms | 23.8 ms | 1526 |
<!-- /profile -->

### Which layers are sensitive to int4

<!-- sensitivity -->
| Only this layer in int4 | Parameters | Perplexity | Change | Per 100M params |
| --- | --- | --- | --- | --- |
| none, all bf16 | 0 | 13.018 |  |  |
| `down_proj` | 78.6M | 13.816 | +0.798 | +1.015 |
| `v_proj` | 9.8M | 13.350 | +0.332 | +3.377 |
| `up_proj` | 78.6M | 13.283 | +0.265 | +0.336 |
| `gate_proj` | 78.6M | 13.171 | +0.153 | +0.195 |
| `q_proj` | 29.5M | 13.125 | +0.107 | +0.362 |
| `o_proj` | 29.5M | 13.090 | +0.071 | +0.242 |
| `k_proj` | 9.8M | 13.071 | +0.053 | +0.539 |
<!-- /sensitivity -->

## How it is measured

- **Model.** [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) at a
  pinned revision. The baseline is bf16, the format the checkpoint ships in.
- **Quantization.** Weight-only int8 and int4 from
  [torchao](https://github.com/pytorch/ao), int4 in groups of 32. Only the linear
  layers inside the decoder blocks are quantized. `lm_head` shares its weight with
  the embedding, so quantizing it would store a second copy.
- **Quality.** Perplexity on the full WikiText-2 raw test set, in non-overlapping
  windows of 1024 tokens.
- **Speed.** Greedy decoding with a KV cache after a 128 token prompt. Only the
  token by token part is timed. The first two runs are discarded, and the tables
  show the median of the rest. The first table generates 128 tokens and times seven
  runs. The batch table generates 64 tokens and times five, to keep it short.
- **Memory.** The bytes the weight tensors hold on the GPU, and the peak memory
  PyTorch allocated while decoding.
- **Profile.** 32 decode steps at batch 1 after the same prompt, timed without the
  profiler, then run again under the PyTorch profiler to add up how long the GPU
  spent running kernels. The rest of each step, the GPU waits for the CPU. Every
  variant is timed before any is profiled, because a process that has run the
  profiler once stays slower afterwards.
- **Layer sensitivity.** Quantize one kind of layer in every block, leave the rest
  in bf16, and measure perplexity again.

Every file in `results/` records the commit, model and dataset revisions, GPU,
driver and library versions. The tables are generated from those files, and CI fails
if the two disagree.

## What it will not tell you

- It covers one model on one GPU. At batch 1 a larger model spends most of its time
  reading weights from memory, which is exactly where smaller weights help, so the
  speed results may not carry over.
- Everything ran in eager mode, with no `torch.compile` and no CUDA graphs. The
  speedups torchao publishes use `torch.compile`, so the speeds here are not
  comparable with those.
- Speed moves more between runs than the IQR within one run suggests. A second
  run of `compare`, kept in `results/compare_repeat.json`, was 2 to 7% faster for
  every variant, with the same perplexity and memory. I would not trust a speed
  difference smaller than that.
- The int4 layout used here (`tile_packed_to_4d`) pads the input side of each
  weight to a multiple of 1024, so int4 takes a little more memory than the bit
  count alone suggests.
- The perplexity code is my own. Compare the rows here with each other, not with
  published figures that use a different window or stride.
- Perplexity is not task accuracy.
- The weights are quantized and the activations are not. Many NPUs need both.

## Reproduce

I ran it on WSL2 (Ubuntu 26.04) with Python 3.14, PyTorch 2.13 and an RTX 5070,
and nowhere else. It needs an NVIDIA GPU and Python 3.11 or newer. Install
[PyTorch with CUDA](https://pytorch.org/get-started/locally/) first.

```bash
pip install -r requirements.txt
python quant_study.py compare
python quant_study.py batch
python quant_study.py sensitivity
python quant_study.py profile
python scripts/render_tables.py
```

## Layout

```text
quant_study.py              the benchmark
results/                    one JSON file per command, created by the first run
scripts/render_tables.py    writes the README tables from results/
scripts/check_no_dashes.py  style check used in CI
```

## License

[MIT](LICENSE)
