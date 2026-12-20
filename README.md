# Text encoder residency in vLLM-Omni

[Upstream PR #12062](https://github.com/vllm-project/vllm-omni/pull/12062) · [Source under test](https://github.com/ackerm0n/vllm-omni/tree/79d3cdfd3d2d90ee7b99126d8b58d77d315fda69) · [中文性能报告](PERFORMANCE_PR_REPORT.md)

The operator chooses how many leading text blocks to retain when the entire encoder cannot fit alongside the DiT. The ordinary and distributed layerwise backends use the same split. The H3 image and video pipelines spend the count on the text stack, leaving the vision stack's prefetch schedule intact. More resident weights mean less memory available for later stages.

## What changed in the CPU experiment

Each arm runs the same 50 synthetic BF16 text blocks with the same weights and inputs on one CPU thread. The only configuration change is `layer_options.text_encoder.resident_layers`. Each process runs 3 traced pairs, 6 warm-up pairs and 40 timed pairs in alternating order. The times cover a simulated stage entry, forward and release using the real layerwise hooks. Trace collection and output comparisons are outside the timer.

| Measurement | 0 resident | 44 resident |
| --- | ---: | ---: |
| Text blocks with prefetch hooks | 50 | 6 |
| Traced weight copies per forward | 51 | 7 |
| Traced bytes per forward | 1,671,168 | 229,376 |
| Text weight bytes kept between calls | 0 | 1,441,792 |
| [First process](hooks/evidence/results/summary.json) mean / p95, ms | 0.919 / 0.936 | 0.552 / 0.570 |
| [Second process](hooks/evidence/repeat/summary.json) mean / p95, ms | 0.944 / 1.019 | 0.566 / 0.601 |

The first streamed block is loaded on entry and prefetched again at wraparound. This accounts for the extra copy in each arm. Every tested output matched the unhooked reference byte for byte. The two processes used the same seed and repeated the same inputs. No transferred-byte ratio here represents measured PCIe traffic.

## Reproduction and scope

- [Microbenchmark](hooks/README.md) includes a script, source hashes, per-input timing, copy traces and output hashes. From this directory, with a checkout at `../vllm-omni` and the dependencies in `hooks/requirements.txt`, run `python -B hooks/run.py --repo ../vllm-omni`.
- [Regression harness and results](validation/README.md) separately test the real H3 staging methods on small tensors, mocked distributed transport, checkpoint fusion and teardown. The scoped run used CPU substitutes for unavailable vLLM interfaces. It passed 194 tests and skipped 4 CUDA cases. Nine additional probes passed.
- These are CPU results. No matched A3 image run was available. The experiment cannot establish full-model latency, device memory, CLIPScore or pixel parity. The report includes an accelerator verification procedure.

OpenAI Codex assisted with the implementation, test harness, analysis and writing.
