"""Weight-only quantization of a small LLM: quality, speed, memory and size.

Five subcommands, each writing one JSON file under results/:

  compare      baseline against int8, int4 and a mixed int4: perplexity, speed, memory, size
  sensitivity  quantize one group of layers at a time and measure the perplexity change
  batch        decode speed against batch size, to see where the overhead goes
  profile      how much of a decode step the GPU spends running kernels, and the CPU
               cost of each linear layer
  compile      decode speed with torch.compile, with and without CUDA graphs

Every variant starts from a fresh copy of the checkpoint, so nothing leaks from
one measurement into the next.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torchao
import transformers
from huggingface_hub import hf_hub_download
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity
from torch.utils._python_dispatch import is_traceable_wrapper_subclass
from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

# Both revisions are pinned, so a later upload cannot change the numbers.
MODEL = "HuggingFaceTB/SmolLM2-360M"
MODEL_REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
DATASET = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
VARIANTS = ["bf16", "int8", "int4"]
GROUP_SIZE = 32
CONTEXT = 1024

# The seven linear layers in every decoder block.
LINEAR_LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
MIXED_KEEPS_BF16 = ("down_proj", "v_proj")
BATCH_SIZES = (1, 8, 32)


LayerFilter = Callable[[torch.nn.Module, str], bool]


def config_for(variant: str) -> Any:
    if variant == "int8":
        return Int8WeightOnlyConfig()
    if variant == "int4":
        # tile_packed_to_4d is the weight layout for PyTorch's built-in int4 kernel,
        # _weight_int4pack_mm. The default layout needs an extra kernel package.
        return Int4WeightOnlyConfig(group_size=GROUP_SIZE, int4_packing_format="tile_packed_to_4d")
    raise ValueError(variant)


def in_blocks(module: torch.nn.Module, name: str) -> bool:
    """Linear layers inside the decoder blocks. lm_head is left alone on purpose:
    it shares its weight with the embedding, so quantizing it stores a second copy."""
    return isinstance(module, torch.nn.Linear) and ".layers." in f".{name}"


def mixed(module: torch.nn.Module, name: str) -> bool:
    """The layers the mixed variant puts in int4: all but the two kinds that int4
    hurts most in the sensitivity results, which stay in bf16."""
    return in_blocks(module, name) and not name.endswith(MIXED_KEEPS_BF16)


def load(variant: str = "bf16", layer_filter: LayerFilter = in_blocks) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REVISION, dtype=torch.bfloat16
    )
    model = model.to("cuda").eval()
    if variant == "mixed":
        variant, layer_filter = "int4", mixed
    if variant != "bf16":
        quantize_(model, config_for(variant), filter_fn=layer_filter)
    return model


def release() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def test_tokens() -> torch.Tensor:
    path = hf_hub_download(DATASET, DATASET_FILE, revision=DATASET_REVISION, repo_type="dataset")
    text = "".join(pq.read_table(path)["text"].to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    return tokenizer(text, return_tensors="pt").input_ids[0]


@torch.inference_mode()
def perplexity(model: torch.nn.Module, ids: torch.Tensor, batch: int = 4) -> tuple[float, int]:
    """Perplexity over non-overlapping windows. The tokens left over after the last
    full window form one shorter window, so the whole test set is used.
    Returns (perplexity, tokens scored)."""
    full = len(ids) // CONTEXT * CONTEXT
    chunks = list(ids[:full].view(-1, CONTEXT).split(batch))
    if full < len(ids):
        chunks.append(ids[full:].unsqueeze(0))
    total, count = 0.0, 0
    for chunk in chunks:
        x = chunk.to("cuda")
        logits = model(x, use_cache=False).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum"
        )
        total += loss.item()
        count += x[:, 1:].numel()
    return math.exp(total / count), count


@torch.inference_mode()
def decode_once(model: torch.nn.Module, prompt: torch.Tensor, new_tokens: int) -> float:
    """Greedy decode with a KV cache. Times only the token-by-token part."""
    out = model(prompt, use_cache=True)
    past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(new_tokens):
        out = model(tok, past_key_values=past, use_cache=True)
        past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    return prompt.shape[0] * new_tokens / (time.perf_counter() - start)


def decode_speed(
    model: torch.nn.Module,
    ids: torch.Tensor,
    batch: int = 1,
    prompt_len: int = 128,
    new_tokens: int = 128,
    repeats: int = 7,
    warmup: int = 2,
) -> dict[str, Any]:
    prompt = ids[: batch * prompt_len].view(batch, prompt_len).to("cuda")
    runs = [decode_once(model, prompt, new_tokens) for _ in range(warmup + repeats)][warmup:]
    q = statistics.quantiles(runs, n=4)
    return {
        "median": statistics.median(runs),
        "iqr": q[2] - q[0],
        "runs": runs,
        "warmup_discarded": warmup,
        "prompt_tokens": prompt_len,
        "new_tokens": new_tokens,
    }


def weight_bytes(model: torch.nn.Module) -> int:
    """Bytes the parameters and buffers hold. Each storage counts once, so the weight
    that lm_head shares with the embedding is not counted twice."""
    seen: set[tuple[int, int]] = set()

    def size(t: torch.Tensor | None) -> int:
        if t is None:
            return 0
        if is_traceable_wrapper_subclass(t):
            # A quantized weight wraps plain tensors: the packed values and their scales.
            names, _ = t.__tensor_flatten__()
            return sum(size(getattr(t, name)) for name in names)
        storage = t.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key in seen:
            return 0
        seen.add(key)
        return storage.nbytes()

    return sum(size(t) for t in [*model.parameters(), *model.buffers()])


def disk_bytes(model: torch.nn.Module) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "weights.pt")
        torch.save(model.state_dict(), path)
        return os.path.getsize(path)


def run_text(*command: str) -> str | None:
    """Output of a command, or None when the tool is missing or refuses."""
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def environment() -> dict[str, Any]:
    changes = run_text("git", "status", "--porcelain", "--", "quant_study.py")
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": run_text("git", "rev-parse", "HEAD"),
        "script_modified": None if changes is None else bool(changes),
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "dataset": f"{DATASET}/{DATASET_FILE}",
        "dataset_revision": DATASET_REVISION,
        "context": CONTEXT,
        "int4_group_size": GROUP_SIZE,
        "gpu": torch.cuda.get_device_name(0),
        "driver": run_text("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torchao": torchao.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def save(name: str, rows: list[dict[str, Any]]) -> None:
    RESULTS.mkdir(exist_ok=True)
    payload = {"environment": environment(), "rows": rows}
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")


def compare(ids: torch.Tensor) -> None:
    rows = []
    for variant in [*VARIANTS, "mixed"]:
        release()
        # PyTorch keeps the cuBLAS workspace that earlier variants allocated, and
        # empty_cache() does not free it, so count only what loading this variant adds.
        # The allocator rounds blocks up by an amount that depends on the order of
        # allocation, so the table shows the tensor bytes and this is kept alongside.
        before = torch.cuda.memory_allocated()
        model = load(variant)
        release()
        row = {
            "variant": variant,
            "weights_bytes": weight_bytes(model),
            "weights_allocated_bytes": torch.cuda.memory_allocated() - before,
        }
        row["decode_tokens_per_s"] = decode_speed(model, ids)
        row["decode_peak_bytes"] = torch.cuda.max_memory_allocated()
        row["perplexity"], row["tokens_scored"] = perplexity(model, ids)
        row["disk_bytes"] = disk_bytes(model)
        rows.append(row)
        print(
            f"{variant:5} ppl {row['perplexity']:.3f}  "
            f"{row['decode_tokens_per_s']['median']:.1f} tok/s "
            f"(iqr {row['decode_tokens_per_s']['iqr']:.1f})  "
            f"weights {row['weights_bytes'] / 1e6:.0f} MB  "
            f"peak {row['decode_peak_bytes'] / 1e6:.0f} MB  "
            f"disk {row['disk_bytes'] / 1e6:.0f} MB",
            flush=True,
        )
        del model
    save("compare", rows)


def sensitivity(ids: torch.Tensor) -> None:
    release()
    model = load()
    base, scored = perplexity(model, ids)
    del model
    rows = [{"group": "none", "perplexity": base, "tokens_scored": scored}]
    print(f"baseline   ppl {base:.3f}", flush=True)
    for group in LINEAR_LAYERS:
        release()
        model = load("int4", lambda m, n, g=group: in_blocks(m, n) and n.endswith(g))
        params = sum(
            m.in_features * m.out_features
            for n, m in model.named_modules()
            if in_blocks(m, n) and n.endswith(group)
        )
        ppl, _ = perplexity(model, ids)
        rows.append({"group": group, "perplexity": ppl, "delta": ppl - base, "parameters": params})
        print(f"{group:10} ppl {ppl:.3f}  delta {ppl - base:+.3f}  {params / 1e6:.1f}M", flush=True)
        del model
    save("sensitivity", rows)


def batch(ids: torch.Tensor) -> None:
    rows = []
    for variant in VARIANTS:
        release()
        model = load(variant)
        for size in (1, 8, 32):
            speed = decode_speed(model, ids, batch=size, new_tokens=64, repeats=5)
            rows.append({"variant": variant, "batch": size, "decode_tokens_per_s": speed})
            print(f"{variant:5} batch {size:3} {speed['median']:.0f} tok/s", flush=True)
        del model
    save("batch", rows)


def layer_cost(layer: torch.nn.Module, calls: int = 200, repeats: int = 5) -> dict[str, Any]:
    """CPU time for one call of a linear layer at batch 1, and how many Python
    functions that call runs. The clock stops without waiting for the GPU, so it
    measures only the CPU's part."""
    x = torch.randn(1, 1, layer.in_features, device="cuda", dtype=torch.bfloat16)
    layer(x)
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(calls):
            layer(x)
        times.append((time.perf_counter() - start) / calls * 1e6)
    torch.cuda.synchronize()
    python_calls = 0

    def count(frame: Any, event: str, arg: Any) -> None:
        nonlocal python_calls
        python_calls += event == "call"

    sys.setprofile(count)
    layer(x)
    sys.setprofile(None)
    return {"cpu_us_per_call": statistics.median(times), "python_calls": python_calls}


@torch.inference_mode()
def profile(ids: torch.Tensor, steps: int = 32) -> None:
    """Time the GPU spends running work during decoding, against the time per step,
    and the CPU cost of one call of each linear layer. The profiler slows the CPU
    side down, so the time per step comes from the same steps run without it. Once
    the profiler has run, the whole process stays slower, so everything is timed
    before anything is profiled."""
    speeds, layers = {}, {}
    for variant in VARIANTS:
        release()
        model = load(variant)
        for size in BATCH_SIZES:
            speeds[variant, size] = decode_speed(model, ids, batch=size, new_tokens=steps)
        block = model.model.layers[0]
        costs = {
            name: layer_cost(getattr(block.self_attn if name in ATTENTION else block.mlp, name))
            for name in LINEAR_LAYERS
        }
        per_step = len(model.model.layers) * sum(c["cpu_us_per_call"] for c in costs.values())
        layers[variant] = {"linear_layers": costs, "linear_cpu_ms_per_step": per_step / 1e3}
        del model
    rows = []
    for variant in VARIANTS:
        release()
        model = load(variant)
        for size in BATCH_SIZES:
            rows.append(profile_steps(model, ids, variant, size, steps, speeds[variant, size]))
        rows[-len(BATCH_SIZES)].update(layers[variant])
        del model
    save("profile", rows)


def profile_steps(
    model: torch.nn.Module,
    ids: torch.Tensor,
    variant: str,
    size: int,
    steps: int,
    speed: dict[str, Any],
) -> dict[str, Any]:
    """Profile the decode steps the speed was measured on and add up the GPU time."""
    prompt = ids[: size * 128].view(size, 128).to("cuda")
    out = model(prompt, use_cache=True)
    past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            out = model(tok, past_key_values=past, use_cache=True)
            past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()
    times: dict[str, list[float]] = {}
    for event in prof.events():
        if event.device_type == DeviceType.CUDA:
            times.setdefault(event.name, []).append(event.device_time / 1e3)
    kernels = {n: t for n, t in times.items() if not n.startswith(("Memset", "Memcpy"))}
    top = sorted(kernels.items(), key=lambda item: sum(item[1]), reverse=True)[:5]
    row = {
        "variant": variant,
        "batch": size,
        "steps": steps,
        "decode_tokens_per_s": speed,
        "gpu_busy_ms_per_step": sum(map(sum, times.values())) / steps,
        "kernels_per_step": sum(map(len, kernels.values())) / steps,
        "top_kernels": [
            {"name": n, "ms_per_step": sum(t) / steps, "calls_per_step": len(t) / steps}
            for n, t in top
        ],
    }
    print(
        f"{variant:5} batch {size:2}  step {size * 1e3 / speed['median']:.1f} ms  "
        f"gpu busy {row['gpu_busy_ms_per_step']:.1f} ms  "
        f"{row['kernels_per_step']:.0f} kernels per step",
        flush=True,
    )
    return row


@torch.inference_mode()
def greedy(
    model: torch.nn.Module,
    step: Callable[..., Any],
    prompt: torch.Tensor,
    new_tokens: int,
    static: bool = False,
    record: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    forced: list[torch.Tensor] | None = None,
) -> float:
    """Greedy decode where step, the model or a compiled version of it, makes each new
    token. Times only the token by token part, like decode_once. static preallocates
    the KV cache, which gives the fixed shapes CUDA graphs need. record collects the
    input token and the next-token logits of every step. forced feeds in those tokens
    instead of the model's own choices, so two setups can be compared on the same
    inputs."""
    length = prompt.shape[1]
    positions = torch.arange(length + new_tokens, device="cuda")
    if static:
        cache = StaticCache(config=model.config, max_cache_len=length + new_tokens)
        out = model(prompt, past_key_values=cache, cache_position=positions[:length])
    else:
        out = model(prompt, use_cache=True)
    past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
    extra = {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(length, length + new_tokens):
        if forced is not None:
            tok = forced[i - length]
        if static:
            torch.compiler.cudagraph_mark_step_begin()
            extra = {"cache_position": positions[i : i + 1]}
        out = step(tok, past_key_values=past, use_cache=True, **extra)
        if record is not None:
            # A copy, because CUDA graphs reuse the output memory on the next step.
            record.append((tok, out.logits[0, -1].to(torch.float32, copy=True)))
        past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    return prompt.shape[0] * new_tokens / (time.perf_counter() - start)


def compiled(ids: torch.Tensor, new_tokens: int = 128, repeats: int = 7, warmup: int = 2) -> None:
    """Decode speed at batch 1 in eager mode, with torch.compile, and with torch.compile
    and CUDA graphs. Each setup is fed the tokens eager mode chose for 32 steps, and its
    next-token logits are compared with eager's at every step. Comparing free-running
    output instead would let one near tie change every token after it."""
    prompt = ids[:128].view(1, 128).to("cuda")
    setups = {
        "eager": (None, False),
        "compile": ("default", False),
        "compile_cuda_graphs": ("reduce-overhead", True),
    }
    rows = []
    for variant in VARIANTS:
        release()
        model = load(variant)
        reference: list[tuple[torch.Tensor, torch.Tensor]] = []
        greedy(model, model, prompt, 32, record=reference)
        inputs = [tok for tok, _ in reference]
        row: dict[str, Any] = {"variant": variant}
        for setup, (mode, static) in setups.items():
            torch._dynamo.reset()
            step = model if mode is None else torch.compile(model, mode=mode, fullgraph=True)
            got: list[tuple[torch.Tensor, torch.Tensor]] = []
            start = time.perf_counter()
            greedy(model, step, prompt, 32, static, record=got, forced=inputs)
            first_call = time.perf_counter() - start
            same, misses, diff = 0, [], 0.0
            for i, ((_, want), (_, have)) in enumerate(zip(reference, got, strict=True)):
                diff = max(diff, (want - have).abs().max().item())
                if want.argmax() == have.argmax():
                    same += 1
                else:
                    top = want.topk(2).values
                    misses.append({"step": i, "eager_top2_gap": (top[0] - top[1]).item()})
            runs = [
                greedy(model, step, prompt, new_tokens, static) for _ in range(warmup + repeats)
            ]
            runs = runs[warmup:]
            q = statistics.quantiles(runs, n=4)
            row[setup] = {
                "median": statistics.median(runs),
                "iqr": q[2] - q[0],
                "runs": runs,
                "warmup_discarded": warmup,
                "new_tokens": new_tokens,
                "first_call_s": first_call,
                "same_next_token_as_eager": same,
                "steps_compared": len(got),
                "steps_that_differ": misses,
                "max_logit_diff_from_eager": diff,
            }
            print(
                f"{variant:5} {setup:20} {row[setup]['median']:6.1f} tok/s "
                f"(iqr {row[setup]['iqr']:.1f})  first call {first_call:.0f} s  "
                f"same next token as eager {same}/{len(got)}, max logit diff {diff:.3f}",
                flush=True,
            )
            del step
        torch._dynamo.reset()
        rows.append(row)
        del model
    save("compile", rows)


def main() -> None:
    commands = {
        "compare": compare,
        "sensitivity": sensitivity,
        "batch": batch,
        "profile": profile,
        "compile": compiled,
    }
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=list(commands))
    args = parser.parse_args()
    commands[args.command](test_tokens())


if __name__ == "__main__":
    main()
