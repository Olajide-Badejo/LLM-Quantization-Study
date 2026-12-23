# LLM Quantization Study

[![ci](https://github.com/Olajide-Badejo/LLM-Quantization-Study/actions/workflows/ci.yml/badge.svg)](https://github.com/Olajide-Badejo/LLM-Quantization-Study/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**What int8 and int4 weights do to the quality, speed, memory and size of a small
language model on one consumer GPU, and which layers pay for it.**

> **Status: the code is here, the measurements are not.** The benchmark has not
> been run yet. The tables below fill in from the files in `results/` once it has.

## Questions

1. How much quality does SmolLM2-360M lose with int8 and int4 weights?
2. Does a smaller model also decode faster, or does the extra work of unpacking the
   weights cancel the gain? Does the answer change with batch size?
3. Which of the seven linear layers in a decoder block is most sensitive to int4?

## Results

### Quality, speed and memory

<!-- compare -->
*Not measured yet.*
<!-- /compare -->

### Speed against batch size

<!-- batch -->
*Not measured yet.*
<!-- /batch -->

### Which layers are sensitive to int4

<!-- sensitivity -->
*Not measured yet.*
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
  show the median of the rest.
- **Memory.** The bytes the weight tensors hold on the GPU, and the peak memory
  PyTorch allocated while decoding.
- **Layer sensitivity.** Quantize one kind of layer in every block, leave the rest
  in bf16, and measure perplexity again.

Every file in `results/` records the commit, model and dataset revisions, GPU,
driver and library versions. The tables are generated from those files, and CI fails
if the two disagree.

## What it will not tell you

- It covers one model on one GPU. A larger model spends more of its time on
  arithmetic, so the speed results may not carry over.
- The perplexity code is my own. Compare the rows here with each other, not with
  published figures that use a different window or stride.
- Perplexity is not task accuracy.
- The weights are quantized and the activations are not. Many NPUs need both.

## Reproduce

Needs Linux or WSL2, Python 3.11 or newer and an NVIDIA GPU. Install
[PyTorch with CUDA](https://pytorch.org/get-started/locally/) first.

```bash
pip install -r requirements.txt
python quant_study.py compare
python quant_study.py batch
python quant_study.py sensitivity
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
