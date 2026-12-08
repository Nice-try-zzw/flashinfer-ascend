"""Independent CPU KV projection and RoPE with cache preservation checks."""

CASE_PARAMETERS = (
    dict(tokens=91, prefix=0, rope_cols=32),
    dict(tokens=1, prefix=91, rope_cols=64),
    dict(tokens=17, prefix=3, rope_cols=64),
    dict(tokens=1, prefix=0, rope_cols=64, heads=1),
    dict(tokens=3, prefix=197, rope_cols=64, heads=5),
    dict(tokens=129, prefix=7, rope_cols=32, heads=10),
)
TOLERANCES = ((0.015625, 0.015625),) * 3


def sample(torch, torch_npu, *, tokens, prefix, rope_cols, heads=20):
    rng = torch.Generator().manual_seed(317)

    def rand(*shape):
        return torch.randn(shape, generator=rng)

    latent = rand(tokens, 512).bfloat16()
    weight = (rand(heads * 448, 512) / 512**0.5).bfloat16()
    q = rand(tokens, heads, 256).bfloat16()
    packed_a = rand(tokens, 1344).bfloat16()
    phase = rand(tokens, rope_cols)
    cos, sin = phase.cos(), phase.sin()
    prefix_k, prefix_v = (rand(prefix, heads, 256).bfloat16() for _ in range(2))
    stride = rope_cols // 32
    c, s = cos[:, None, ::stride], sin[:, None, ::stride]

    def rotate(x):
        even, odd = x.float().unflatten(-1, (32, 2)).unbind(-1)
        return torch.stack((even * c - odd * s, odd * c + even * s), -1).flatten(-2).bfloat16()

    project = (latent.float() @ weight.float().T).bfloat16()
    key, value = project.reshape(tokens, heads, 448).split((192, 256), dim=-1)
    expected_q = torch.cat((q[..., :192], rotate(q[..., 192:])), -1)
    expected_k = torch.cat((key, rotate(packed_a[:, None, 1280:]).expand(-1, heads, -1)), -1)
    expected = expected_q, torch.cat((prefix_k, expected_k)), torch.cat((prefix_v, value))
    device_inputs = tuple(torch_npu.npu_format_cast(x.npu(), 2) if x.numel() else None
                          for x in (latent, weight, q, packed_a, cos, sin, prefix_k, prefix_v))
    return device_inputs, {}, expected


def verify_effect(torch, _call, args, _options, outputs):
    q, k, v = outputs
    q_prefix = q[..., :192].cpu().view(torch.int16)
    original_q_prefix = args[2][..., :192].cpu().view(torch.int16)
    assert torch.equal(q_prefix, original_q_prefix)
    if args[-2] is not None:
        for actual, prefix in zip((k, v), args[-2:]):
            assert torch.equal(actual[:len(prefix)].cpu().view(torch.int16), prefix.cpu().view(torch.int16))
