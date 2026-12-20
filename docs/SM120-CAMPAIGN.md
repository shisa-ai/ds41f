# SM120 campaign: DeepSeek-V4.1-Flash on four RTX PRO 6000s

**Status: planning only.** Last updated 2026-12-20 UTC; hardware inventory and
source inspection were recorded on 2026-10-20 UTC. SM120 kernel qualification,
communication benchmarks, model validation, and performance tuning have not run.
This document does not start a campaign or change either runtime.

## Objective and scope

Establish a correct, reproducible inference configuration for DeepSeek-V4.1-Flash
on **4 × RTX PRO 6000 Blackwell Workstation Edition**, then optimize interactive
decode and concurrent serving without trading away model quality.

The main candidate is a **DeepInfer SM120 compute backend with PCIe-compatible
communication**. Use DeepInfer's Hopper [PR #92][hopper-pr] as an integration and
testing reference, not as an SM120 implementation. Compare against a qualified
four-GPU reference baseline on this machine; do not assume that replacing the
existing DS41F runtime is necessarily the fastest route to useful performance.

The user reports that the tensors fit across these four GPUs. Treat capacity as
plausible, not as the primary objection to the port. Still measure the selected
runtime's complete footprint: replicated weights, Engram storage, caches,
communication buffers, temporary allocations, and CUDA graph pools. A fit in one
sharding scheme does not establish a fit in another.

Initial scope is single-host, text-only inference. Multi-node deployment, a
pipeline-parallel implementation, full replacement of the serving stack, and
SM100-style fused kernels are not prerequisites for initial bring-up.

## Evidence and provenance

| Item | Evidence at planning time |
| --- | --- |
| DS41F checkout | `/home/lhl/ds41f`, commit `4ccf98375d96640a91cec6190e62d7a6226d8237` before this document |
| DeepInfer checkout | `/home/lhl/DeepInfer`, commit `774ce244b87cc0eb8d4b94ab9f5de2ab22049f01` |
| Hopper comparison | PR #92, inspected head `0f7a87221d96648a298359ebe0b13405ed5e659f`; open at inspection |
| Hopper results | PR author reports end-to-end operation on four and eight H20-3e GPUs; not reproduced here |
| Tensor fit | User-reported; no independent SM120 model-load or peak-memory measurement in this assessment |
| SM120 throughput | No campaign measurements yet |

The existing [optimization plan](OPTIMIZE.md), [results](OPTIMIZE-RESULTS.md), and
[README](../README.md) describe a **different H20-3e, TP4 campaign**. TP means
tensor parallelism. Those results are historical evidence, not an SM120 baseline.
They also retain unresolved whole-prompt correctness and quality limitations;
do not inherit a passing correctness claim merely because a saved decode test
used the same post-prefill state in both arms.

The external model and server paths cited by the README,
`/root/glm-testing/ds41f/inference` and
`/root/glm-testing/ds41f/serve/server.py`, were not readable or available from this
environment at inspection. Recover and pin the actual implementation, checkpoint,
and launch procedure before depending on that baseline. No replacement paths
have been established.

## Verified machine inventory

The following is from read-only `nvidia-smi` queries on 2026-10-20 UTC, not a
transfer benchmark. All four GPUs report driver `615.71.09`.

| GPU index | PCI bus ID | Reported memory, MiB | Reported maximum PCIe generation | Maximum width |
| --- | --- | ---: | ---: | --- |
| 0 | `00000000:01:00.0` | 97,887 | 4 | ×16 |
| 1 | `00000000:21:00.0` | 97,887 | 5 | ×16 |
| 2 | `00000000:C1:00.0` | 97,887 | 5 | ×16 |
| 3 | `00000000:E1:00.0` | 97,887 | 5 | ×16 |

- All GPUs report NUMA affinity 0 and CPU affinity 0–47.
- Every off-diagonal topology entry is `NODE`: traffic traverses PCIe host
  bridges within one NUMA node. No pair is reported as NVLink-connected.
- Peer-to-peer read and write capability is `OK` for every GPU pair.
- This establishes reported capability, not transfer correctness, achieved
  bandwidth, latency, or concurrent-link behavior.
- **GPU 0's reported link-generation limit differs from GPUs 1–3.** Investigate
  negotiated links under load and the host/device link limits before treating
  ranks as equal-cost. The cause and performance impact are not established.
  A uniform `NODE` matrix does not prove uniform transfer performance.

Reproduce the inventory with:

```bash
nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id,pcie.link.gen.max,pcie.link.width.max --format=csv
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
```

Record GPU UUIDs and physical-to-process rank mappings with benchmark manifests;
indices alone are not stable identifiers.

## Architecture and implementation work

SM120 is not a smaller SM100 with interchangeable kernels. NVIDIA documents
SM100's `tcgen05` matrix instructions and Tensor Memory separately from SM120's
warp-level `mma.sync` instructions. SM120 supports native block-scaled FP8/FP4,
including mixed inputs, through [CUTLASS][cutlass-sm120]. The issue is matching
DeepInfer's operations, layouts, and scheduling, not a lack of FP4 arithmetic.
NVIDIA lists a maximum of 99 KB shared memory per block on SM120 versus 227 KB on
SM100; tile sizes and buffering may need redesign. See the [instruction
reference][ptx] and [tuning guide][tuning].

| Component | Required work | Initial approach |
| --- | --- | --- |
| Device detection and builds | Add capability handling, accurate device metadata, and dependency targets. `deep_cluster/hardware/device.py` rejects non-major-10 NVIDIA devices in `get_bf16_tflops_limit()`. | Small explicit SM120 path; do not pretend the device is SM100. |
| FP8 linears and attention projections | Match block scales, packed UE8M0 scale representation, layouts, accumulation, and output quantization. | Qualify existing SM120 implementations before writing replacements. |
| Routed experts | Implement grouped FP8-activation/FP4-weight computation, routing weights, activation/clipping, and variable token counts. | Keep expert weights resident in FP4; avoid a persistent FP8 expansion that changes the memory budget. |
| Sparse attention | Support the actual V4.1 sparse prefill/decode operations and FP8/FP4 cache layouts. | Replace the pinned FlashMLA path; generic attention support is insufficient. |
| Indexer and top-k | Preserve scoring, candidate selection, paged-cache addressing, and tie behavior. | Reuse portable code and references; qualify architecture-specific paths separately. |
| Fused operations | SM100-only Mega MoE, Mega Gate, and Mega mHC are not portable defaults. | Start with correct unfused paths. Reintroduce fusion only for measured bottlenecks. |
| Communication | Provide working expert dispatch/combine over this PCIe topology. | Use a portable correctness-first transport, then optimize measured costs. |
| Engram | Resolve table location and lookup semantics without assuming an RDMA-capable network adapter. | Qualify host lookup/copy or GPU storage within the measured budget. |
| Runtime features | Qualify CUDA graphs, cache management, speculative decoding, and serving independently. | Start with ordinary decoding; expand only after each correctness gate passes. |

The pinned DeepGEMM documents SM90/SM100 support, and pinned FlashMLA documents
SM100/SM103 support. Changing a compiler target does not supply the missing SM120
kernels. The Hopper PR is useful for interfaces, tests, and unfused substitutions,
but its FP8 GEMM uses Hopper WGMMA, which is also not an SM120 instruction path.

Disabling Mega MoE is insufficient: DeepInfer's unfused branch still allocates a
DeepEP `EPBuffer` (`deepinfer/model_executor/models/v4_modules/mlp.py`). The
pinned [DeepEP requirements][deepep] specify NVLink for intranode communication
and RDMA for internode communication. NVIDIA reporting PCIe peer access does not
establish that this DeepEP configuration works. The Hopper PR's NCCL fallback
covers context-parallel all-gather, not every communication path. DeepInfer also
defaults to CPU RDMA storage for Engram on NVIDIA
(`deepinfer/model_executor/parallel_utils/userbuffer.py`).

## Initial execution model and alternatives

The initial DeepInfer candidate is:

- **EP4:** expert parallelism across all four GPUs, holding a subset of each
  layer's routed experts on each GPU.
- **DP4:** four attention/data-parallel ranks handling distinct requests, with
  the relevant non-expert weights replicated.
- **CP1:** no context parallelism initially, avoiding its additional all-gathers.
- Ordinary decoding first; CUDA graphs and DSpark speculative decoding are
  separately qualified extensions.

This is a proposed target, not a working launch configuration. Reuse compatible
checkpoint formats where possible, but pin the exact checkpoint revision; the
older DS41F conversion and DeepInfer's default checkpoint must not be assumed
identical.

Compare this candidate with a restored, qualified DS41F TP4 configuration when
available. The communication patterns differ: the existing DS41F placement code
describes expert work followed by an all-reduce, while DeepInfer routes tokens
between attention ranks and expert owners. The remote-assignment reasoning below
applies to the proposed DeepInfer EP/DP layout, not automatically to DS41F TP4.

Layer or pipeline sharding is a later architectural alternative, not an expert
permutation. It may reduce expert dispatch traffic but serialize layer execution
and reduce the weight bandwidth available to one request. Neither implementation
cost nor a performance advantage has been established here.

## Expert placement hypotheses

Expert weights stay resident during normal inference. Dispatch sends token
activations to expert owners and combine returns results. Rebalancing, unlike a
normal inference step, can transfer large expert weights.

Under balanced source traffic with no source/expert affinity and one copy of each
expert, approximately three quarters of expert assignments in EP4 are remote,
regardless of a permutation of expert IDs. This is not a network-byte estimate:
destination grouping, quantization, and output reduction affect wire traffic.

| Hypothesis | Possible benefit | Required evidence or risk |
| --- | --- | --- |
| Spread hot experts across GPUs | Reduce time waiting for the busiest rank. | Per-layer, per-step compute skew on held-out traffic. |
| Replicate hot experts | Share compute and potentially serve more assignments locally. | Spare memory, replica-aware routing, unchanged logical expert choices, and measured local-hit gains. |
| Account for source rank and link costs | Reduce expensive transfers, including a potentially slower GPU 0 link. | Source-to-expert counts and measured directional/concurrent transfer costs; do not optimize from topology labels alone. |
| Co-locate frequently co-selected experts | Reduce destination fan-out when the transport can reuse transfers. | May concentrate compute and lose parallelism; compare both effects end to end. |
| Keep a static or slowly updated placement | Avoid repeated weight-transfer and synchronization costs. | Measure workload drift and amortization before adding frequent rearrangement. |
| Give requests affinity to favorable ranks | Increase locality for stable routing patterns. | Prompt/continuation predictability, queue balance, fairness, and state-movement cost. |

DeepInfer's `deepinfer/model_executor/eplb/policy.py` already assigns replicas to
hot experts and greedily places them to reduce historical peak rank load. Its
caller aggregates usage across source ranks before placement. The policy has no
source-to-expert traffic matrix or pairwise link-cost input. It is an expert
compute-load balancer, not a PCIe-locality optimizer.

DS41F's [`expert_placement.py`](../src/ds41f/backend/expert_placement.py) already
supports equal-count greedy placement, paired gate/weight permutation, artifact
hashing, and application audits. These are useful baseline/provenance mechanisms,
not an implementation of replica-aware DeepInfer routing. Its permutation-only
artifact format must not silently be reused to describe replicated experts.

Start with equal expert-slot counts, as required by existing layouts. Unequal
capacity or replica counts per rank require explicit layout, routing, and loader
support. A candidate placement must preserve logical expert identities and
weights; changing the model's router to prefer different local experts is a
separate model-quality experiment.

## Campaign checklist and gates

All execution items below are open. Complete each with saved evidence, or retain
its concrete blocker and clearing action. No timing estimate or partial kernel
success closes a later gate.

| ID | Deliverable and acceptance evidence | Dependency / initial status |
| --- | --- | --- |
| G0 | Pin checkpoint, runtime sources, environment, GPU/rank mapping, and intended workload. Select primary latency/concurrency targets and regression limits before tuning. | Open. Recover external baseline sources or select another independent reference; workload targets are not yet chosen. |
| G1 | Measure the selected model layout's per-rank peak memory and host memory, including cache/graph/workspace reserves and Engram. | After G0. User-reported tensor fit is not this measurement. |
| G2 | Record directional peer-transfer latency/bandwidth, simultaneous bidirectional and four-rank contention, and dispatch/combine-shaped payloads. Validate data integrity and graph replay where used. | Inventory complete; measurements open. Resolve GPU 0's reported generation limit. Can proceed independently of model bring-up. |
| G3 | Qualify SM120 linears, expert kernels, sparse attention/cache, indexer/top-k, and required small operations against independent references. | After operand contracts and reference inputs are pinned in G0. Record the actual backend selected for every operation. |
| G4 | Run a single-host EP4/DP4/CP1 model with compatible transport and Engram storage. Establish ordinary prefill/decode correctness and memory safety. | Requires G1, G2, and G3; port not implemented. |
| G5 | Establish a matched SM120 baseline, all-rank timing breakdowns, routing traces, and end-to-end quality. Include model-only and served measurements where a server is available. | After G4; historical H20 timings are not a substitute. |
| G6 | Compare static load-balanced placement, measured-cost/source-aware placement, and bounded hot-expert replication on held-out traffic. Include rearrangement overhead. | After G5 and sufficient memory headroom; each candidate retains a rollback baseline. |
| G7 | Qualify CUDA graphs and then speculative decoding, including acceptance/rejection state handling; rerun affected performance and quality rows. | After ordinary execution passes. Report actual accepted output tokens, not verifier positions. |
| G8 | Publish a reproducible configuration, raw samples, manifests, known limitations, and a recommended latency/throughput operating point. | Requires the claimed workload rows and all applicable correctness gates to pass. A negative performance result is valid. |

For G3/G4, retain independent reference/candidate prefill state and test decode
from each arm's own state. Check cache positions and contents, masks, expert
identity, route weights, and quantization semantics. Use exact checks for discrete
invariants; define justified numerical tolerances and held-out quality criteria
before candidate qualification. Small floating-point differences can alter
near-tied routing or tokens. Document them rather than requiring arbitrary
cross-architecture bit equality or silently accepting quality loss.

Do not weaken a failed gate to keep a faster candidate. Keep correctness
instrumentation, such as full-logit capture, out of timed performance runs.

## Measurement matrix and result records

Start with this bounded matrix; record any capacity limit explicitly rather than
dropping a failing row. Expand long-context testing only after the initial budget
and cache correctness pass.

| Dimension | Initial coverage |
| --- | --- |
| Prompt length | 512, 2,048, and 8,192 tokens |
| Active requests | 1, 2, 4, and 8; record actual batch composition, not just submitted concurrency |
| Output length | 256 requested output tokens for controlled timing; record actual lengths and stopping policy |
| Traffic | Held-out natural coding/chat prompts; fixed-token runs for isolated comparisons, labeled separately |
| Execution | Prefill, steady decode, and complete served requests where available |
| Placement | Unmodified ownership, static load balance, then source/link-aware and replication candidates |
| Decode mode | Ordinary decoding baseline; speculative decoding as a separate qualified arm |

Report time to first token, median and tail inter-token latency, aggregate useful
output tokens/s, per-request output rate, and per-GPU peak memory. Record the
number of samples behind tail statistics. Separate queueing, input processing,
expert compute, dispatch/combine, Engram, and host synchronization where traces
permit. Time the slowest participating rank; do not sum overlapping profiler
spans as if they were a serial critical path.

For placement analysis, capture per-layer/per-step expert loads, source-rank
counts, destination fan-out, local-hit rate, transferred bytes, rank wait times,
and rearrangement time/bytes. First determine whether the limit is small-message
latency, link contention, expert compute, weight bandwidth, or scheduling.

Use warmup and interleaved baseline/candidate runs under comparable machine
conditions. Preserve raw samples; report contention and clock/power conditions.
Accept a performance claim only when it exceeds run-to-run variation and meets
the predeclared regression/quality limits. Single-request and throughput winners
may be different configurations.

Proposed artifact layout, to be created when execution begins:

```text
results/sm120/<run-id>/
  manifest.json
  hardware.txt
  memory.json
  transport.json
  correctness.json
  routing.json
  placement.json
  latency.json
  quality.json
  summary.md
```

These are planned outputs, not existing scripts or results. Use
[`ds41f.manifest`](../src/ds41f/manifest.py) where its schema applies; extend rather
than mislabel records for replicas or another runtime. Pin code/dependency
revisions, checkpoint identity, source hashes, commands, flags, precision,
Engram location, cache limits, graph/speculation settings, traffic/seed,
placement hash, GPU UUID/rank mapping, and driver/toolkit versions. All ranks
must use the same intended mapping, with weight/gate identity audited before
pointer-table construction or graph capture. Dynamic rearrangement needs its
own graph/pointer-lifetime qualification.

## Decision rules and unresolved questions

- If PCIe communication is small on the critical path, prioritize kernels and
  batching rather than building a complex placement optimizer.
- If rank compute skew dominates, test ordinary load balancing before replication.
- If communication dominates and source affinity is stable, test locality-aware
  placement and replicas against memory and queueing costs.
- If GPU 0 is measurably link-limited, include that asymmetry in placement and
  rank/request mapping. Any hardware reconfiguration is separate from this plan.
- If EP4 fails to beat a qualified TP4 baseline for the target workload, retain
  TP4 or revisit the execution model; completing a port does not prove it is faster.
- Avoid porting every Mega fusion before a profile establishes its value.

Before execution, settle the exact checkpoint and storage layout, baseline source
availability, primary workload/SLO (service-level objective), memory headroom,
and usable communication/Engram paths. The rough source-review estimate is
**several engineer-weeks for a constrained correct port and months for broad
qualification and tuning**, assuming experienced GPU-kernel development and
hardware access. It is not a schedule commitment or a throughput prediction.

## Sources

External sources were inspected on 2026-10-20 UTC. NVIDIA's `latest` documentation
can change; archive relevant versions with execution manifests.

- [DeepInfer Hopper PR #92][hopper-pr] and its [pinned SM90 deployment notes][hopper-doc].
- [Pinned DeepInfer source][deepinfer] for platform gates, expert parallelism,
  communication, and expert load balancing.
- [Pinned DeepGEMM requirements][deepgemm] and [pinned FlashMLA requirements][flashmla].
- [Pinned DeepEP requirements and communication APIs][deepep].
- [NVIDIA SM120 matrix-multiplication support][cutlass-sm120],
  [PTX instruction support][ptx], and [Blackwell resource limits][tuning].

[hopper-pr]: https://github.com/deepseek-ai/DeepInfer/pull/92
[hopper-doc]: https://github.com/DarkraiHL/DeepInfer/blob/0f7a87221d96648a298359ebe0b13405ed5e659f/doc/sm90.md
[deepinfer]: https://github.com/deepseek-ai/DeepInfer/tree/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01
[deepgemm]: https://github.com/deepseek-ai/DeepGEMM/tree/1fc9c66975ee322d628b3288534ca0e9ce12a64d
[flashmla]: https://github.com/deepseek-ai/FlashMLA/tree/2e5429fc5653bab6e081f09477126f731882a6a9
[deepep]: https://github.com/deepseek-ai/DeepEP/tree/93eb6eb238127e96c6d7a4a625a6dad158348509
[cutlass-sm120]: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms
[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma
[tuning]: https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy
