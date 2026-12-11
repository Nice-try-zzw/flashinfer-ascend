import torch
import torch_npu
from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import (
    _cores,
    _tiles,
    prepare_attn_epilogue,
)


def quantize_mxfp8_reference(y):
    groups = y.float().reshape(*y.shape[:-1], y.shape[-1] // 32, 32)
    maximum = groups.abs().amax(dim=-1)
    exponent = torch.frexp(maximum).exponent - 1
    scale = torch.exp2((exponent - 8).float())
    scale = torch.where(maximum == 0, torch.ones_like(scale), scale)
    payload = (groups / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return payload.float() * scale.unsqueeze(-1)


torch.npu.set_device(0)
t, ng, k1, k2, n2 = 1536, 1, 4096, 1024, 5120
warmup_runs, measured_runs = 20, 100
print(f"CONFIG t={t} ng={ng} tiles={_tiles(t, ng, _cores(0))}", flush=True)
x = ((torch.arange(t * ng * k1, dtype=torch.int32) % 257 - 128) / 256)
x = x.to(torch.bfloat16).reshape(t, ng, k1)
woa = torch.zeros((k2, k1), dtype=torch.bfloat16)
woa_indices = (torch.arange(k2) * 37) % k1
woa[torch.arange(k2), woa_indices] = 1
wob = torch.zeros((n2, k2), dtype=torch.float8_e4m3fn)
wob_indices = (torch.arange(n2) * 13) % k2
wob[torch.arange(n2), wob_indices] = 1
descale = torch.full((n2, k2 // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
y = x[:, 0, woa_indices]
y_dequantized = quantize_mxfp8_reference(y).reshape(t, k2)
expected = y_dequantized[:, wob_indices].to(torch.bfloat16)
inputs = tuple(tensor.npu() for tensor in (x.reshape(t, ng * 8, 512), woa, wob, descale))
del x, woa, wob, descale, y, y_dequantized
prepared = prepare_attn_epilogue(*inputs)
actual = prepared.run()
torch.npu.synchronize()
actual_cpu = actual.cpu()
max_error = (actual_cpu.float() - expected.float()).abs().max().item()
exact = torch.equal(actual_cpu, expected)
print(f"ACCURACY shape={tuple(actual.shape)} max_abs_error={max_error} exact={exact}", flush=True)
if not exact:
    raise AssertionError("T1536 NG1 result mismatches reference")
del actual_cpu, expected
for _ in range(warmup_runs - 1):
    prepared.run()
torch.npu.synchronize()
print(f"WARMUP_COMPLETE runs={warmup_runs}", flush=True)
for _ in range(measured_runs):
    prepared.run()
torch.npu.synchronize()
print(f"MEASURED_COMPLETE runs={measured_runs}", flush=True)
print("T1536_NG1_MSPROF_RUN_PASSED", flush=True)
