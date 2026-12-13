import sys, json, torch, torch_npu
sys.path.insert(0, "/home/z00981887/opt-epilogue-bf16/src")
from tools.bench import build_inputs, measure, compare
from flashinfer.catlass_dsl.attention.attn_epilogue import attn_epilogue as ae

K1, N1, N2, MX = 4096, 1024, 5120, 32
NZ = 29
CASES = [(1536, 1), (768, 2), (8, 1), (32, 2), (96, 8), (256, 8), (1024, 1)]
dev_id = int(sys.argv[1]) if len(sys.argv) > 1 else 4
dev = torch.device("npu", dev_id)
torch.npu.set_device(dev)

rows = []
for t, ng in CASES:
    x, woa, wob, descale = build_inputs(t, ng, dev, seed=11 + t + ng)
    K2, kg = ng * N1, ng * N1 // 64
    # one-time weight preprocessing (host-side transpose: device e4m3/e8m0 transpose
    # falls back to the aicpu Transpose kernel, which faults on this driver)
    w_nz = torch_npu.npu_format_cast(wob.cpu().t().contiguous().npu(), NZ)
    sc_kn = descale.cpu().reshape(N2, kg, 2).permute(1, 0, 2).contiguous().npu()
    woa3 = woa.view(ng, N1, K1)
    xb = x.view(t, ng, K1).permute(1, 0, 2).contiguous()

    def run3():
        yy = torch_npu.npu_transpose_batchmatmul(
            xb, woa3, perm_x2=[0, 2, 1], perm_y=[1, 0, 2]).reshape(t, K2)
        q, s = torch_npu.npu_dynamic_mx_quant(yy, axis=-1, dst_type=292, block_size=32)
        return torch_npu.npu_quant_matmul(q, w_nz, sc_kn,
                                          pertoken_scale=s.view(torch.float8_e8m0fnu),
                                          output_dtype=torch.bfloat16)

    prepared = ae.prepare_attn_epilogue(x, woa3.view(-1, K1), wob, descale)
    ours = measure(lambda: prepared.run(), 5, 30)["device_ms"] * 1e3
    small = measure(run3, 5, 30)["device_ms"] * 1e3
    acc = compare(run3(), prepared.run(), 0.02, 0.02)
    rows.append(dict(T=t, NG=ng, ours_us=ours, small3_us=small))
    print(f"T={t:5d} NG={ng} ours={ours:7.2f} small3={small:7.2f} ratio={small / ours:5.2f}x "
          f"agree={acc['ok']} max_abs={acc['max_abs_error']}", flush=True)
    del x, woa, wob, descale, woa3, xb, w_nz, sc_kn, prepared
    torch.npu.empty_cache()

o = sum(r["ours_us"] for r in rows)
s = sum(r["small3_us"] for r in rows)
print(f"SUM ours={o:.1f}us small3={s:.1f}us ratio={s / o:.2f}x")
json.dump(rows, open("/home/z00981887/opt-epilogue-bf16/src/evidence/dyn/small_ops_mx.json", "w"),
          indent=1)
