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
   13.017 to 13.037 with int8 (0.15% worse) and to 14.910 with int4 (14.5% worse).
   Two runs gave exactly the same perplexity, so even the small int8 change is not
   noise.
2. **In eager PyTorch, smaller weights decode slower. Compiled with CUDA graphs,
   int8 is 1.6 times as fast as bf16 and int4 1.5 times.** In eager mode int8 and
   int4 decode 27 to 33% slower than bf16 at every batch size from 1 to 32 (37.9
   and 40.1 tokens/s against 56.2 at batch 1), even though their weights take 43%
   and 57% less memory. The profile shows why. In a 16.7 ms bf16 step the GPU runs
   kernels for only 3.4 ms, and even at batch 32 it is busy for only about a
   quarter of the step. The rest of the time it waits for the CPU. One call of a
   quantized layer costs the CPU 39 to 49 µs, against about 12 µs in bf16. Over
   the 224 linear layers that adds 7.7 ms per step for int8 and 6.5 ms for int4,
   most of the 9.6 and 8.5 ms they add in total. Compiling the model and replaying
   it with CUDA graphs removes that overhead: bf16 then decodes 359 tokens/s, int8
   573 and int4 542. `torch.compile` alone is not enough. Without CUDA graphs, int8
   only ties bf16 (153 tokens/s each) and int4 is slower (112). Fed the same
   tokens, every compiled model picks the same next token as eager in at least 30
   of 32 steps, and each step where they differ is a near tie in eager, with the
   top two tokens at most 0.125 apart.
3. **`down_proj` hurts the most in total, `v_proj` the most for its size, and
   keeping both in bf16 does not beat int8.** Quantizing only `down_proj` adds 0.80
   to the perplexity, 42% of what full int4 adds. `v_proj` is eight times smaller
   than `gate_proj` but adds twice as much (0.33 against 0.15), which makes it the
   most sensitive layer per parameter by a factor of three. The seven changes add
   up to 1.78, close to the 1.89 from quantizing everything at once. Keeping
   `down_proj` and `v_proj` in bf16 and the rest in int4 (the mixed row) gives
   13.672, which recovers 65% of the int4 loss, and the five kinds of layer it
   quantizes add 0.656, almost exactly the 0.649 their separate changes predict.
   But it needs 422 MB, more than int8's 410 MB, while int8 loses only 0.02. On
   this model, int8 is better on both counts.

## Results

### Quality, speed and memory

<!-- compare -->
| Weights | Perplexity | Decode tok/s (IQR) | Weights on GPU | Peak | On disk |
| --- | --- | --- | --- | --- | --- |
| bf16 | 13.017 | 56.2 (1.7) | 724 MB | 790 MB | 724 MB |
| int8 | 13.037 | 37.9 (2.3) | 410 MB | 467 MB | 411 MB |
| int4 | 14.910 | 40.1 (2.1) | 311 MB | 376 MB | 311 MB |
| mixed | 13.672 | 40.7 (1.5) | 422 MB | 489 MB | 422 MB |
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
| Weights | Batch | Time per step | GPU busy | GPU idle | Kernels per step |
| --- | --- | --- | --- | --- | --- |
| bf16 | 1 | 16.7 ms | 3.4 ms | 13.3 ms | 1302 |
| bf16 | 8 | 16.8 ms | 3.9 ms | 12.9 ms | 1302 |
| bf16 | 32 | 17.8 ms | 4.5 ms | 13.3 ms | 1398 |
| int8 | 1 | 26.3 ms | 5.8 ms | 20.5 ms | 1974 |
| int8 | 8 | 26.7 ms | 6.4 ms | 20.3 ms | 1974 |
| int8 | 32 | 27.1 ms | 7.1 ms | 20.0 ms | 2070 |
| int4 | 1 | 25.2 ms | 2.7 ms | 22.4 ms | 1526 |
| int4 | 8 | 25.3 ms | 3.1 ms | 22.2 ms | 1750 |
| int4 | 32 | 26.0 ms | 5.0 ms | 21.0 ms | 1750 |
<!-- /profile -->

### CPU cost of one linear layer call

<!-- layers -->
| CPU time per call (Python calls) | bf16 | int8 | int4 |
| --- | --- | --- | --- |
| `q_proj` | 12 µs (5) | 47 µs (8) | 43 µs (16) |
| `k_proj` | 12 µs (5) | 46 µs (8) | 42 µs (16) |
| `v_proj` | 12 µs (5) | 48 µs (8) | 41 µs (16) |
| `o_proj` | 12 µs (5) | 46 µs (8) | 43 µs (16) |
| `gate_proj` | 13 µs (5) | 49 µs (8) | 41 µs (16) |
| `up_proj` | 13 µs (5) | 46 µs (8) | 41 µs (16) |
| `down_proj` | 13 µs (5) | 46 µs (8) | 39 µs (16) |
| all 7 kinds, every block | 2.8 ms | 10.5 ms | 9.3 ms |
<!-- /layers -->

### With torch.compile

<!-- compile -->
| Decode tok/s (IQR), batch 1 | Eager | torch.compile | torch.compile + CUDA graphs |
| --- | --- | --- | --- |
| bf16 | 55 (0.8) | 153 (7.6) | 359 (1.3) |
| int8 | 35 (0.3) | 153 (9.7) | 573 (21.1) |
| int4 | 35 (0.6) | 112 (2.3) | 542 (5.9) |
<!-- /compile -->

### Which layers are sensitive to int4

<!-- sensitivity -->
| Only this layer in int4 | Parameters | Perplexity | Change | Per 100M params |
| --- | --- | --- | --- | --- |
| none, all bf16 | 0 | 13.017 | | |
| `down_proj` | 78.6M | 13.815 | +0.798 | +1.015 |
| `v_proj` | 9.8M | 13.348 | +0.332 | +3.374 |
| `up_proj` | 78.6M | 13.282 | +0.265 | +0.337 |
| `gate_proj` | 78.6M | 13.170 | +0.154 | +0.195 |
| `q_proj` | 29.5M | 13.123 | +0.106 | +0.361 |
| `o_proj` | 29.5M | 13.088 | +0.072 | +0.243 |
| `k_proj` | 9.8M | 13.070 | +0.053 | +0.538 |
<!-- /sensitivity -->

## How it is measured

- **Model.** [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) at a
  pinned revision. The baseline is bf16, the format the checkpoint ships in.
- **Quantization.** Weight-only int8 and int4 from
  [torchao](https://github.com/pytorch/ao), int4 in groups of 32. Only the linear
  layers inside the decoder blocks are quantized. `lm_head` shares its weight with
  the embedding, so quantizing it would store a second copy. int4 uses torchao's
  `tile_packed_to_4d` layout, which pads the input side of each weight to a
  multiple of 1024. The mixed variant puts everything in int4 except `down_proj`
  and `v_proj`, the two kinds of layer int4 hurts most, which stay in bf16.
- **Quality.** Perplexity on the full WikiText-2 raw test set, in non-overlapping
  windows of 1024 tokens. The 892 tokens after the last full window form one
  shorter window, so every token in the test set is used.
- **Speed.** Greedy decoding with a KV cache after a 128 token prompt. Only the
  token by token part is timed. The first two runs are discarded, and the tables
  show the median of the rest. The first table generates 128 tokens and times seven
  runs. The batch table generates 64 tokens and times five, to keep it short.
  Everything runs in eager PyTorch except the `torch.compile` table.
- **Repeatability.** A second run of `compare`, kept in
  `results/compare_repeat.json`, gave identical perplexity and memory and speeds
  within 2.4% of the first. Eager speeds measured by different commands spread
  further, up to 15% for int4 (40.1 tokens/s in `compare`, 34.9 in the compile
  run). The CPU is an i7-14700K, and WSL2 does not control whether the decode
  thread runs on a performance or an efficiency core, which is the likely cause.
  Only speed differences larger than that spread are treated as findings.
- **Memory.** The bytes the weight tensors hold on the GPU, and the peak memory
  PyTorch allocated while decoding.
- **Profile.** 32 decode steps at batch 1, 8 and 32 after the same prompt, timed
  without the profiler, then run again under the PyTorch profiler to add up how
  long the GPU spent running kernels. The rest of each step, the GPU waits for the
  CPU. Everything is timed before anything is profiled, because a process that has
  run the profiler once stays slower afterwards.
- **Layer cost.** One linear layer of each kind, called 200 times at batch 1 with
  the clock stopped before waiting for the GPU, which gives the CPU's share of a
  call. The number in brackets is how many Python functions one call runs.
- **torch.compile.** The same 128 token decode at batch 1, with the model compiled
  as one graph. CUDA graphs need fixed shapes, so that column preallocates the KV
  cache. Each compiled setup is fed the 32 tokens eager mode chose, and its
  next-token logits are compared with eager's at every step.
- **Layer sensitivity.** Quantize one kind of layer in every block, leave the rest
  in bf16, and measure perplexity again.

Every file in `results/` records the commit, model and dataset revisions, GPU,
driver and library versions. The tables are generated from those files, and CI fails
if the two disagree.

## Reproduce

I ran it on WSL2 (Ubuntu 26.04) with Python 3.14, PyTorch 2.13, an RTX 5070 and
an i7-14700K.
It needs an NVIDIA GPU and Python 3.11 or newer. Install
[PyTorch with CUDA](https://pytorch.org/get-started/locally/) first.

```bash
pip install -r requirements.txt
python quant_study.py compare
python quant_study.py batch
python quant_study.py sensitivity
python quant_study.py profile
python quant_study.py compile
python scripts/render_tables.py
```

## Layout

```text
quant_study.py              the benchmark
results/                    one JSON file per command, plus a second compare run
scripts/render_tables.py    writes the README tables from results/
scripts/check_no_dashes.py  style check used in CI
```

## License

[MIT](LICENSE)
