"""CPU-only synthetic encoder experiment. Invoke through run.py."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
import local_cpu  # Load import shims before the selected source files.
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.layerwise_backend import LayerWiseOffloadBackend, LayerwiseOffloadHook
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan

SEED, N, WIDTH, TOKENS, WARMUP, REPEATS = 12062, 50, 128, 8, 6, 40
DTYPE = torch.bfloat16
DIR = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])


def digest(tensor):
    return sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def weights(model):
    return {name: digest(value) for name, value in model.state_dict().items()}


class Encoder(nn.Module):
    """Only the text stack is used. Two vision blocks check stack selection."""
    def __init__(self):
        super().__init__()
        self.text_model = nn.Module()
        self.vision = nn.Module()
        self.text_model.layers = nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(N))
        self.vision.blocks = nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(2))

    def forward(self, x):
        for layer in self.text_model.layers:
            x = x + layer(x) * 0.125
        return x

    def load_to_device(self):
        # The toy stack has no non-block parameters to stage.
        pass

    def offload_to_cpu(self):
        for hook in getattr(self, "_omni_layerwise_hooks", ()):
            hook.offload_layer()


class Pipeline(nn.Module):
    _dit_modules = []
    _encoder_modules = ["text_encoder"]
    _vae_modules = []
    _resident_modules = []
    _offload_plan = OffloadPlan(
        encoder_component_types={"text_encoder": "text_encoder"},
        encoder_block_attrs={"text_encoder": ("vision.blocks", "text_model.layers")},
        resident_encoder_block_attrs={"text_encoder": ("text_model.layers",)},
        on_demand_component_paths=frozenset({"text_encoder"}),
    )

    def __init__(self):
        super().__init__()
        self.text_encoder = Encoder()


def setup(reference, k):
    public = {
        "mode": "layer", "components": ["text_encoder"], "pin_memory": False,
        "layer_options": {"text_encoder": {"weight_transfer": "rank-local", "resident_layers": k}},
    }
    config = OffloadConfig.from_od_config(SimpleNamespace(diffusion_offload_config=public, dlo_chunk_size_mb=64))
    assert config.strategy == OffloadStrategy.LAYER_WISE and config.resident_layers_for("text_encoder") == k
    pipe = deepcopy(reference)
    assert weights(pipe) == weights(reference)
    backend = LayerWiseOffloadBackend(config, torch.device("cpu"))
    backend.enable(pipe)
    enc = pipe.text_encoder
    def attached(block):
        reg = getattr(block, "_hook_registry", None)
        return reg is not None and reg.get_hook("layerwise_offload") is not None
    text_hooks = [i for i, block in enumerate(enc.text_model.layers) if attached(block)]
    assert text_hooks == list(range(k, N))
    assert all(attached(block) for block in enc.vision.blocks)
    return pipe, backend, {"config": public, "hooked_text_indices": text_hooks,
                           "vision_hooks": len(enc.vision.blocks)}


def check_storage(enc, k):
    amounts = [layer.weight.untyped_storage().nbytes() for layer in enc.text_model.layers]
    assert amounts == [WIDTH * WIDTH * 2] * k + [0] * (N - k)
    assert all(layer.weight.untyped_storage().nbytes() == 0 for layer in enc.vision.blocks)
    return sum(amounts)


def request(enc, x):
    enc.load_to_device()
    try:
        return enc(x)
    finally:
        enc.offload_to_cpu()


class Trace(TorchDispatchMode):
    """Count completed CPU aten.copy_ calls from the real hook-owned backing tensors.
    No changes to hook implementations. Trace passes are separate from timing.
    """
    def __init__(self, enc):
        super().__init__()
        self.ids = {id(block): i for i, block in enumerate(enc.text_model.layers)}
        self.sources = {buf.data_ptr(): self.ids.get(id(hook.next_block), -1)
                        for hook in enc._omni_layerwise_hooks
                        for buf in hook.dtype_cpu_flattened_weights.values()}
        self.copies = []
        self.events = {"pre_forward": [], "post_forward": [], "prefetch_layer": []}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.copy_.default and args[1].data_ptr() in self.sources:
            dst, src = args[:2]
            assert src.device.type == dst.device.type == "cpu"
            assert src.dtype == dst.dtype == DTYPE
            assert src.data_ptr() != dst.data_ptr() and src.numel() == dst.numel()
            self.copies.append({"layer": self.sources[src.data_ptr()], "bytes": src.nbytes})
        return result

    def profile(self, frame, event, arg):
        if event != "call" or frame.f_code.co_name not in self.events:
            return
        hook = frame.f_locals.get("self")
        if isinstance(hook, LayerwiseOffloadHook):
            name = frame.f_code.co_name
            if name == "prefetch_layer":
                self.events[name].append({"layer": self.ids[id(hook.next_block)],
                                          "non_blocking": frame.f_locals["non_blocking"]})
            else:
                self.events[name].append(self.ids[id(frame.f_locals["module"])])


def verify(y, expected):
    assert y.dtype == DTYPE and torch.isfinite(y).all()
    assert torch.equal(y, expected) and digest(y) == digest(expected)
    return {"sha256": digest(y), "max_abs_diff": (y.float() - expected.float()).abs().max().item()}


def stats(samples):
    ordered = sorted(samples)
    return {"count": len(samples), "mean_ms": statistics.mean(samples),
            "median_ms": statistics.median(samples), "stdev_ms": statistics.stdev(samples),
            "min_ms": min(samples), "max_ms": max(samples),
            "p95_nearest_rank_ms": ordered[(95 * len(samples) + 99) // 100 - 1]}


@torch.no_grad()
def measure():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ref = Pipeline().to(dtype=DTYPE).eval()
    original = weights(ref)
    inputs = [torch.randn(TOKENS, WIDTH).to(DTYPE) for _ in range(REPEATS + WARMUP)]
    expected = [ref.text_encoder(x) for x in inputs]
    assert len({digest(y) for y in expected}) == len(inputs)
    arms = {k: setup(ref, k) for k in (0, 44)}
    rows, traces, summary = [], [], {}
    for k, (pipe, _, metadata) in arms.items():
        enc = pipe.text_encoder
        after_offload = check_storage(enc, k)
        for i in range(3):
            trace = Trace(enc)
            prior = sys.getprofile()
            with trace:
                sys.setprofile(trace.profile)
                try:
                    out = request(enc, inputs[i])
                finally:
                    sys.setprofile(prior)
            accuracy = verify(out, expected[i])
            assert trace.events["pre_forward"] == trace.events["post_forward"] == list(range(k, N))
            assert [c["layer"] for c in trace.copies] == [p["layer"] for p in trace.events["prefetch_layer"]]
            assert all(c["bytes"] == WIDTH * WIDTH * 2 for c in trace.copies)
            assert sorted(set(c["layer"] for c in trace.copies)) == list(range(k, N))
            traces.append({"k": k, "input_id": i, "input_sha256": digest(inputs[i]), **accuracy,
                           "hook_calls": trace.events, "cpu_copies": trace.copies})
            check_storage(enc, k)
        counts = [len(t["cpu_copies"]) for t in traces if t["k"] == k]
        assert len(set(counts)) == 1
        summary[k] = {**metadata, "resident_text_weight_bytes_between_calls": after_offload,
                      "pre_forward_calls": len(trace.events["pre_forward"]),
                      "post_forward_calls": len(trace.events["post_forward"]),
                      "prefetch_calls": len(trace.events["prefetch_layer"]),
                      "copy_count": len(trace.copies),
                      "cpu_copy_bytes": sum(c["bytes"] for c in trace.copies)}
    for i, (x, target) in enumerate(zip(inputs, expected, strict=True)):
        order = (0, 44) if i % 2 == 0 else (44, 0)
        for pos, k in enumerate(order):
            enc = arms[k][0].text_encoder
            start = time.perf_counter_ns()
            result = request(enc, x)
            duration = time.perf_counter_ns() - start
            rows.append({"phase": "warmup" if i < WARMUP else "timed", "input_id": i, "k": k,
                         "position": pos, "duration_ns": duration, "input_sha256": digest(x),
                         "reference_sha256": digest(target), **verify(result, target)})
            check_storage(enc, k)
    for k, (pipe, backend, _) in arms.items():
        backend.disable()
        assert not backend.enabled and weights(pipe) == original
        for layer in [*pipe.text_encoder.text_model.layers, *pipe.text_encoder.vision.blocks]:
            registry = getattr(layer, "_hook_registry", None)
            assert registry is None or registry.get_hook("layerwise_offload") is None
        verify(pipe.text_encoder(inputs[-1]), expected[-1])
        summary[k]["restored_tensors"] = len(original)
        summary[k]["timing"] = stats([r["duration_ns"] / 1e6 for r in rows if r["k"] == k and r["phase"] == "timed"])
    diff = [summary[k]["cpu_copy_bytes"] for k in (0, 44)]
    delta = [sum(r["duration_ns"] * (1 if r["k"] == 0 else -1) for r in rows if r["input_id"] == i) / 1e6
             for i in range(WARMUP, WARMUP + REPEATS)]
    report = {
        "scope": "Synthetic CPU BF16, simulated encoder lifecycle, real PyTorch and upstream layerwise hooks. No accelerator, PCIe, TP, model, or images.",
        "revision": sys.argv[2],
        "platform": [platform.system(), platform.machine(), platform.python_version(), torch.__version__],
        "torch_cpu_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "seed": SEED, "layers": N, "width": WIDTH, "input_rows": TOKENS, "warmup_pairs": WARMUP,
        "timed_pairs": REPEATS, "trace_pairs": 3, "all_outputs_equal_to_unhooked_reference": True,
        "max_abs_diff": max(r["max_abs_diff"] for r in rows),
        "results": summary, "fraction_fewer_cpu_copy_bytes": 1 - diff[1] / diff[0],
        "paired_latency_ms_k0_minus_k44": stats(delta), "faster_pairs_k44": sum(d > 0 for d in delta),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "shim_sha256": sha256((DIR / "local_cpu.py").read_bytes()).hexdigest(),
    }
    OUT.mkdir()
    for filename, data in (("summary.json", report), ("weights.json", original), ("traces.json", traces)):
        (OUT / filename).write_text(json.dumps(data, indent=2) + "\n")
    (OUT / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    measure()
