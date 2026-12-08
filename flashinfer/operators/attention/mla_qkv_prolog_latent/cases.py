"""Independent reference for the private CATLASS and Ascend C latent stage."""

CASE_PARAMETERS = (
    dict(tokens=1),
    dict(tokens=64, eps_q=1e-3, eps_kv=1e-4),
    dict(tokens=65),
    dict(tokens=91),
    dict(tokens=128),
    dict(tokens=129),
    dict(tokens=256),
    dict(tokens=257, eps_q=1e-3, eps_kv=1e-4),
    dict(tokens=511),
    dict(tokens=512),
    dict(tokens=513),
    dict(tokens=4096),
)
TOLERANCES = ((0.015625, 0.015625),) * 3


def sample(torch, torch_npu, *, tokens, eps_q=1e-6, eps_kv=1e-6):
    rng = torch.Generator().manual_seed(317)

    def normal(shape, scale=1):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    hidden = normal((tokens, 2048))
    weight = normal((1344, 2048), 2048 ** -0.5)
    gamma_q = normal((768,), 0.02) + 1
    gamma_kv = normal((512,), 0.02) + 1
    packed = torch.nn.functional.linear(hidden, weight)
    q, kv, _ = packed.float().split((768, 512, 64), dim=-1)

    def norm(x, gamma, eps):
        reciprocal = (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
        return (x * reciprocal * gamma.float()).bfloat16()

    inputs = tuple(torch_npu.npu_format_cast(x.npu(), 2) for x in (hidden, weight, gamma_q, gamma_kv))
    return inputs, dict(eps_q=eps_q, eps_kv=eps_kv), (
        packed, norm(q, gamma_q, eps_q), norm(kv, gamma_kv, eps_kv),
    )
