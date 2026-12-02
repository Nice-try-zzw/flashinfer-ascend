# MlaEpilogue A3 Stage015 + event-fix validation report

## Scope and immutable identities

- Original PR head: `82db0257e779e5491b69337def6773e9ef5dfad8`.
- Product commit: `93f18af` (full hash is recorded by the PR update receipt).
- Candidate spec: `9be52726c5a0b1d5a121541f1fc64665fd13fffa9708e47d0481d41a4e40e40e`.
- Kernel SHA256: `6a665fc2dad202827369c43d865083d80590a9140e268721c1f1ef0c4b52ee46`.
- Op-package SHA256: `7bb979481f57d88e89d5984ac220ca778a558bbe771409950d743d23c5269379`.
- Caller tensors remain ND; public invocation and ABI are unchanged. Fixed K order, FP32 accumulation and BF16 CAST_RINT are preserved. S=1M was not run.

## Functional correctness

| Suite | Result | Attribution / limitation |
|---|---|---|
| Commercial L0 main campaign | 5000/5000 distinct S; 250,000 fused calls; 127,948,800 sampled values; 50-call full-output determinism | Six initial dual-benchmark failures received independent 1000-seed rechecks |
| Statistical rechecks | S=102/531/559/740/818 PASS | S=168 remains the only strict aggregate-RMSE FAIL |
| Real ST positive paths | 52/52 PASS (all L0/L1), including S=131071/131072 | Sentinel and input-immutability checks passed |
| Special values | 80/80 PASS, 240 fused calls | Independent FP64 golden and unfused-chain nonfinite comparison |
| ATK mixed tolerance | 31/31 execution and accuracy PASS | No separate accuracy caveat |
| ATK native high_performance | 31/31 execution SUCCESS; 1/31 native accuracy PASS | The same 30 inputs fail MARE on the unfused chain 30/30 and pass mixed tolerance; not newly introduced |
| L2 negative cases | 16 FAIL; not green | All 21 status/detail records exactly match original PR head 82db025, so this PR adds no L2 difference. Pre-existing validation/error-code gaps are not claimed as fixed |

### S=168 localization

The original case was decomposed using the real fused workspace and the same-input unfused chain:

- RoPE: 163,840/163,840 sampled values bitwise equal.
- GEMM1: 40,960/40,960 sampled values bitwise equal.
- GEMM2: 7/25,600 values differ, each exactly one BF16 ULP; fusion is closer to FP64 for 4 and the chain for 3.
- All 1000 statistical-recheck samples satisfy project matched-ratio tolerance with zero ErrorCount, while the predefined aggregate-RMSE rule still fails (median ratio 1.00000753595, 95% CI lower 1.00000004885).

This supports a GEMM2 accumulation/rounding explanation. It is not presented as strict statistical equivalence.

### Event-ID root cause and fix

CATLASS `BlockMmadTla` leaves `l0CEventList[0]` uninitialized in unit-flag mode but consumes it for MTE1_M flag operations. The operator-side `UnitFlagEventInitBlock` initializes it without changing external CATLASS or the ABI.

- Instrumented S=96 initcheck: 48 PRIVATE 4-byte errors before, zero after (`No error detected`).
- Real ST L0: 6/6 PASS for the non-instrumented candidate.
- Candidate and Stage015 outputs are bitwise equal at S=1/96/97/100/168/480/481/16385 (5 calls per shape, deterministic, immutable and sentinel-clean).
- All 5000 main-campaign and 6000 recheck records exactly match the corresponding prior recorded metrics. This is explicitly a metric-level comparison, not a saved-output bitwise claim.

### Sanitizer disposition

Official CANN `-g -sanitizer` instrumentation produced correct numerical outputs in normal execution and all four tools. Structured diagnostics are reported separately:

- S=1 after event-fix: one RoPE 8192-byte report plus 73 L1 480-byte tail reports.
- S=96 racecheck: 3261 potential hazards, all within one AIV block and PIPE_V with ordered serial numbers. A RoPE-only kernel reproduces the exact count without CATLASS/AIC/cross-core work.
- SyncAll-only reproduces all 72 FFTS_BASE_ADDR register warnings; no memcheck ERROR was observed.
- Synccheck reports redundant queue waits, not incorrect arithmetic.
- Fresh executor/workspace calls with 0xA5/0x5A initialization produce bitwise-identical valid outputs at S=1 and S=168; only unwritten c-padding bytes change.

These diagnostics are not silently converted into a zero-report sanitizer PASS. Invalid raw executor-reuse attempts and pre-kernel harness configuration failures are excluded from product conclusions.

## Final cold-L2 performance

Protocol: unfused four-ACLNN chain, Stage015 and the event-fix candidate; 3 rounds per S; whole-machine strict-idle3 before each single-shape unit and a passing after-check. Only `valid_attempt.txt` units are aggregated. Median values below are recomputed from raw per-round CSV records.

- Geometric mean chain/candidate: **1.051056x** (candidate approximately 5.11% faster overall).
- Geometric mean chain/Stage015: **1.048786x**.
- Geometric mean candidate/Stage015: **0.997840x** (event-fix approximately 0.22% faster overall, effectively neutral).
- Candidate is faster than the chain at 28/35 shapes and slower at 7: S=1/768/1536/2048/2304/4096/9216. These regressions are disclosed; per-shape >1.0 is not used as a universal acceptance gate.

| S | Chain us | Stage015 us | Candidate us | Chain/Candidate | Candidate/Stage015 |
|---:|---:|---:|---:|---:|---:|
| 1 | 129.965 | 148.806 | 150.426 | 0.8640 | 1.0109 |
| 70 | 175.327 | 163.207 | 161.006 | 1.0889 | 0.9865 |
| 96 | 170.607 | 160.906 | 161.266 | 1.0579 | 1.0022 |
| 100 | 185.407 | 170.367 | 167.267 | 1.1085 | 0.9818 |
| 102 | 186.027 | 168.047 | 171.447 | 1.0850 | 1.0202 |
| 128 | 180.907 | 175.147 | 168.367 | 1.0745 | 0.9613 |
| 150 | 275.211 | 203.828 | 203.268 | 1.3539 | 0.9973 |
| 229 | 265.411 | 254.110 | 249.010 | 1.0659 | 0.9799 |
| 384 | 390.436 | 349.734 | 348.654 | 1.1198 | 0.9969 |
| 481 | 478.739 | 430.537 | 429.937 | 1.1135 | 0.9986 |
| 482 | 481.479 | 429.037 | 429.497 | 1.1210 | 1.0011 |
| 512 | 482.099 | 436.777 | 433.457 | 1.1122 | 0.9924 |
| 768 | 527.641 | 578.003 | 578.703 | 0.9118 | 1.0012 |
| 1024 | 798.592 | 734.149 | 731.309 | 1.0920 | 0.9961 |
| 1536 | 945.038 | 1016.501 | 1017.621 | 0.9287 | 1.0011 |
| 2048 | 1263.791 | 1313.152 | 1313.513 | 0.9621 | 1.0003 |
| 2304 | 1391.976 | 1460.958 | 1460.778 | 0.9529 | 0.9999 |
| 2560 | 1796.972 | 1597.244 | 1593.044 | 1.1280 | 0.9974 |
| 4095 | 2545.382 | 2516.661 | 2515.801 | 1.0118 | 0.9997 |
| 4096 | 2447.778 | 2505.180 | 2496.940 | 0.9803 | 0.9967 |
| 8190 | 5134.085 | 4961.079 | 4938.237 | 1.0397 | 0.9954 |
| 8191 | 5123.725 | 4938.777 | 4927.517 | 1.0398 | 0.9977 |
| 8192 | 5020.601 | 4945.417 | 4929.717 | 1.0184 | 0.9968 |
| 9216 | 5582.963 | 5542.762 | 5584.604 | 0.9997 | 1.0075 |
| 10239 | 6470.659 | 6139.586 | 6138.306 | 1.0541 | 0.9998 |
| 10240 | 6328.633 | 6143.065 | 6142.726 | 1.0303 | 0.9999 |
| 12288 | 7504.860 | 7368.595 | 7366.615 | 1.0188 | 0.9997 |
| 16384 | 10197.108 | 9719.129 | 9720.789 | 1.0490 | 1.0002 |
| 16385 | 10186.008 | 9818.553 | 9826.553 | 1.0366 | 1.0008 |
| 24576 | 15350.114 | 14453.518 | 14478.260 | 1.0602 | 1.0017 |
| 32768 | 20779.210 | 19132.744 | 19150.285 | 1.0851 | 1.0009 |
| 32769 | 20805.073 | 19177.348 | 19193.969 | 1.0839 | 1.0009 |
| 65536 | 42127.267 | 39052.141 | 39159.965 | 1.0758 | 1.0028 |
| 131071 | 86726.269 | 79090.023 | 79094.164 | 1.0965 | 1.0001 |
| 131072 | 84704.852 | 79020.227 | 79037.047 | 1.0717 | 1.0002 |

## Evidence archives

- `FINAL_CANDIDATE_L0_20261201.tar.gz` — SHA256 `cac343fbe9ccdf05b2b249829d44c46dc161d127e4118bc48a2616b0335a6418`.
- `FINAL_CANDIDATE_SUPPLEMENTAL_20261201.tar.gz` — SHA256 `ac2f45d361a6e847b4b2af9a13267f969aeded99df220640af828e0939be287a`.
- `FINAL_CANDIDATE_PERFORMANCE_20261202.tar.gz` — SHA256 `4989f697ccad953b7cde37523a47e7fd84149ecb3a6995785b2e449ff35e947c`.
- `STAGE015_DIFFERENTIAL_ATTRIBUTION_20261201.tar.gz` — SHA256 `52e1c836fe5d035c95015532130ca24d8d0e287d4a349869155cdce6fb19fca4`.
- `STAGE015_CHAIN_CLARIFICATION_ADDENDUM_20261201.tar.gz` — SHA256 `748093e9ccb8e76cdd15ec3923d009474bdde82653fb815b6ea07523f2717bd9`.

## Final interpretation

Within the stated valid-input coverage, no new fusion-specific out-of-tolerance, nonfinite, non-deterministic or workspace-sensitive valid output was found relative to the unfused chain. This is **not** an all-tests-green or release-qualification claim: S=168 strict RMSE equivalence remains unresolved, pre-existing L2 failures remain unchanged, and sanitizer diagnostics remain explicitly disclosed.

No external NPU process was killed or reset. Invalid or externally polluted attempts were not aggregated. User-authorized cleanup removed only unreferenced invalid profiler output directories; all valid attempts and cleanup records were preserved.
