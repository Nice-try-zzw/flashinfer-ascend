import sys, json, torch, torch_npu
sys.path.insert(0, "/home/z00981887/opt-epilogue-bf16/src")
from tools.bench import build_inputs, measure
from flashinfer.catlass_dsl.attention.attn_epilogue import attn_epilogue as ae

K1, N1, N2, MX = 4096, 1024, 5120, 32
NZ = 29
mode = sys.argv[1]
only = sys.argv[2] if len(sys.argv) > 2 else ""
cases = [(d["inputs"]["T"], d["inputs"]["NG"]) for d in
         (json.loads(l) for l in open("/home/z00981887/opt-epilogue-bf16/src/workload.jsonl"))]
if only:
    cases = [c for c in cases if str(c[1]) == only]
dev = torch.device("npu", 4)
torch.npu.set_device(dev)
rows = []
for t, ng in cases:
    x, woa, wob, descale = build_inputs(t, ng, dev, seed=11 + t + ng)
    K2, kg = ng * N1, ng * N1 // 64
    if mode == "ours":
        prepared = ae.prepare_attn_epilogue(x, woa.view(-1, K1), wob, descale)
        fn = prepared.run
    else:
        w_nz = torch_npu.npu_format_cast(wob.cpu().t().contiguous().npu(), NZ)
        sc_kn = descale.cpu().reshape(N2, kg, 2).permute(1, 0, 2).contiguous().npu()
        woa3 = woa.view(ng, N1, K1)
        xb = x.view(t, ng, K1).permute(1, 0, 2).contiguous()

        def fn():
            yy = torch_npu.npu_transpose_batchmatmul(
                xb, woa3, perm_x2=[0, 2, 1], perm_y=[1, 0, 2]).reshape(t, K2)
            q, s = torch_npu.npu_dynamic_mx_quant(yy, axis=-1, dst_type=292, block_size=32)
            return torch_npu.npu_quant_matmul(q, w_nz, sc_kn,
                                              pertoken_scale=s.view(torch.float8_e8m0fnu),
                                              output_dtype=torch.bfloat16)

    us = min(measure(fn, 10, 50)["device_ms"] * 1e3 for _ in range(2))
    rows.append(dict(T=t, NG=ng, us=us))
    print(f"T={t:5d} NG={ng} {mode:6s} us={us:7.2f}", flush=True)
    del x, woa, wob, descale
    torch.npu.empty_cache()
json.dump(rows, open(f"/tmp/full_{mode}.json", "w"))
print("SUM", mode, round(sum(r["us"] for r in rows), 1))
