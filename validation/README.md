# CPU regression checks for vLLM-Omni #12062

Source revisions on [the PR branch](https://github.com/vllm-project/vllm-omni/pull/12062/commits)

| Git revision | Role | Results |
| --- | --- | --- |
| `b839226cdc4ac480124551552978cebe446741f1` | Upstream comparison | The layer config accepts zero and rejects nonzero text residency. |
| `f3e34eb6fe23f7da1aaa17bac68b4029c8567858` | Earlier PR revision | [Three regression probes failed](reproduced-before.log). |
| `79d3cdfd3d2d90ee7b99126d8b58d77d315fda69` | Updated PR | [194 passed, four CUDA cases skipped](h312062-tests.log). [Nine standalone probes passed](h312062-repro.log). [All applicable pre-commit hooks passed](h312062-final.log). |

The three probes in `test_12062_behavior.py` cover an unloaded rank, positive residency without a block plan, and a legacy positional `OffloadPlan` argument. Six extra cases in `test_cpu_lifecycle.py` use a small BF16 encoder with two vision blocks, 50 text layers and 0, 44 or 50 resident text layers. They exercise two backends, multiple inputs, an interrupted stage and teardown. They do not load checkpoints, generate images, run accelerator kernels or establish throughput. Log paths are shortened to `<env>` and `<probes>`.

A further regression checked an encoder loaded from a local safetensors file. On the earlier candidate `7257b62c`, the [fused weight assertion failed](mmap-before-excerpt.log). The updated backend materializes checkpoint slices and applies deferred transforms before a resident block is used. The regression is part of the 194 cases above.

## Reproduction

Use a clean checkout of the appropriate revision. The commands below assume the current directory contains the evidence files. Python 3.12.13 ran the CPU checks on macOS arm64. Use a virtual environment.

```bash
git clone -b perf/encoder-resident-layers https://github.com/ackerm0n/vllm-omni.git source
checks="$PWD/validation"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r "$checks/requirements.txt"
cd source
git checkout --detach 79d3cdfd3d2d90ee7b99126d8b58d77d315fda69
python -B "$checks/local_cpu.py"
python -B "$checks/local_cpu.py" "$checks/test_12062_behavior.py" "$checks/test_cpu_lifecycle.py" --tb=short
```

On a separate checkout at `f3e34eb6`, pass only `"$checks/test_12062_behavior.py"` to the harness to reproduce the three failures. On upstream `b839226c`, run `H3_EXPECT_REJECTION=1 python -B "$checks/local_cpu.py" "$checks/test_cpu_lifecycle.py"` to check that the old parser rejects a nonzero text count.

The harness bypasses package initialization and the global test setup. It substitutes unavailable vLLM imports, CPU platform interfaces and a minimal pipeline class. It reads the plan, component declarations and stage methods from the tested checkout. It imports the actual encoder module, hook and offload code. The harness explicitly selects the checkout's pytest configuration so probes outside the checkout can reuse the same markers. The mixed test simulates a second rank. Repository CI with vLLM, multiple devices and real transfers is separate.

With the project's regular development environment, the key new checks can also run without the harness.

```bash
pytest -q tests/diffusion/offloader/test_plan_resolver.py::TestEncoderResidentLayers \
  tests/diffusion/offloader/test_distributed_layerwise_backend.py::TestDistributedComponentSelection::test_dit_allgather_with_text_encoder_resident_layers \
  tests/diffusion/offloader/test_layerwise_backend.py::test_encoder_residency_only_hooks_streamed_blocks \
  tests/diffusion/models/minimax_h3/test_minimax_h3_dlo_lifecycle.py::test_encoder_resident_layers_survive_repeated_staging
pre-commit run --from-ref b839226cdc4a --to-ref 79d3cdfd3d2d
```
