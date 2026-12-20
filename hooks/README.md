# CPU evidence for text-encoder residency in vLLM-Omni PR #12062

[PR #12062](https://github.com/vllm-project/vllm-omni/pull/12062) lets a layerwise-offloaded text encoder retain a configurable prefix of its blocks. This offline experiment compares `resident_layers=0` and `44` on the **same commit**, using a toy BF16 text stack on CPU. It measures the real PyTorch copies issued by the rank-local hooks and checks the tensors after each pass.

## What this measures

- The public offload settings, plan resolver, hook registry and `LayerWiseOffloadBackend` come from the recorded Git revision. The CPU loader supplies logging, a CPU stream platform and package namespaces. It loads two upstream validation helpers without importing the full server.
- A synthetic encoder has 50 bias-free 128 × 128 linear layers. Each applies a residual update of `x + 0.125 * layer(x)` to an 8 × 128 input. The two additional vision blocks verify that residency selects the text stack only. The forward pass never executes vision layers.
- The toy encoder has no non-block parameters. Its load method is empty and its release method invokes the upstream hooks after every pass. **The production H3 encoder, model weights, non-block stager and serving lifecycle are outside this experiment.** CPU results do not quantify NPU performance, PCIe traffic, peak device memory, image quality or end-to-end generation time.

## Reproduce offline

Use a local Git clone of vLLM-Omni containing the [tested commit](https://github.com/vllm-project/vllm-omni/commit/79d3cdfd3d2d90ee7b99126d8b58d77d315fda69). The reference environment uses Python 3.12, PyTorch and NumPy. No model download, server, accelerator or vLLM installation is required.

```bash
python -B run.py --repo ../../vllm-omni
```

The runner reads committed source with `git show` and records its SHA-256 hashes. It launches two fresh Python processes sequentially and compares the traces, tensor digests and per-input results. The default destination is a fresh temporary directory. To test a different commit, pass `--revision SHA`. To save a new archive, pass `--out NEW_DIRECTORY`. An existing archive will never be overwritten.

## Read the evidence

Both runs use seed 12062 and one intra-op and inter-op thread. They use matching inputs and parameter bytes across arms. Three trace pairs are separate from six warm-up pairs and 40 timed pairs. The timed pairs alternate AB and BA order. Timing covers the simulated load, forward and release. Profiling, setup and verification are excluded. Each output is checked for finite values and compared with the unhooked reference via `torch.equal` and SHA-256. Disabling the backend must restore all 52 weight tensors and remove all hooks.

Trace records identify completed `aten.copy_` operations by the source address of each hook's backing tensor. Only the layer index and logical payload size are saved. The first streamed block requires an initial synchronous fetch, then the circular prefetch ring fetches it again at the end. As a result, the reduction in hooked blocks and the reduction in bytes copied differ. The counters cover tensor payloads from the toy text layers only.

| File | Contents |
| --- | --- |
| `evidence/upstream.sha256` | Relative source paths and source digests for the selected revision |
| `evidence/{results,repeat}/summary.json` | Commit, environment, configuration, copy counts, timing statistics and script hashes |
| `evidence/{results,repeat}/timing.jsonl` | Nanoseconds, execution order, input and output digests and maximum absolute error per pass |
| `evidence/{results,repeat}/traces.json` | Hook order, prefetch targets, blocking flags and observed CPU copies |
| `evidence/{results,repeat}/weights.json` | Initial tensor digests checked again after backend shutdown |

The two runs repeat the same seeded inputs. Their timings reflect CPU execution and Python scheduling on the recorded host architecture. The repetitions provide a reproducibility check without introducing additional prompt diversity.
