"""Independent vector-stage reference, including bitwise cache preservation."""

from flashinfer.operators.attention.mla_qkv_prolog_postprocess.operator import PACKED_KV_HEAD

CASE_PARAMETERS = (
    dict(tokens=91, prefix=0, rope_cols=32),
    dict(tokens=1, prefix=91, rope_cols=64),
    dict(tokens=17, prefix=3, rope_cols=64),
    dict(tokens=1, prefix=0, rope_cols=32, heads=1),
    dict(tokens=17, prefix=3, rope_cols=64, heads=5),
    dict(tokens=1, prefix=91, rope_cols=64, heads=10),
)
TOLERANCES = ((0.015625, 0.015625),) * 2 + ((0, 0),)


def sample(torch, torch_npu, *, tokens, prefix, rope_cols, heads=20):
    rng = torch.Generator().manual_seed(317)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    q, a, kv = (rand(*shape).bfloat16()
                 for shape in ((tokens, heads, 256), (tokens, 1344), (tokens, heads * PACKED_KV_HEAD)))
    phase = rand(tokens, rope_cols)
    cos, sin = phase.cos(), phase.sin()
    prefix_k, prefix_v = (rand(prefix, heads, 256).bfloat16() for _ in range(2))
    stride = rope_cols // 32
    c, s = cos[:, None, ::stride], sin[:, None, ::stride]

    def rotate(x):
        even, odd = x.float().unflatten(-1, (32, 2)).unbind(-1)
        return torch.stack((even * c - odd * s, odd * c + even * s), -1).flatten(-2).bfloat16()

    key, value = kv.reshape(tokens, heads, PACKED_KV_HEAD).split((192, 256), dim=-1)
    expected_q = torch.cat((q[..., :192], rotate(q[..., 192:])), -1)
    expected_k = torch.cat((key, rotate(a[:, None, 1280:]).expand(-1, heads, -1)), -1)
    expected = expected_q, torch.cat((prefix_k, expected_k)), torch.cat((prefix_v, value))
    device_inputs = tuple(torch_npu.npu_format_cast(x.npu(), 2) if x.numel() else None
                          for x in (q, a, kv, cos, sin, prefix_k, prefix_v))
    return device_inputs, {}, expected


def verify_effect(torch, _call, args, _options, outputs):
    q, k, v = outputs
    assert torch.equal(q[..., :192].cpu().view(torch.int16), args[0][..., :192].cpu().view(torch.int16))
    if args[-2] is not None:
        for actual, prefix in zip((k, v), args[-2:]):
            assert torch.equal(actual[:len(prefix)].cpu().view(torch.int16), prefix.cpu().view(torch.int16))
