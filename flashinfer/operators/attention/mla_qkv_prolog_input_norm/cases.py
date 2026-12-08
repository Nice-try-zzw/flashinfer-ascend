"""Check residual accumulation, both rounding steps, custom epsilon and row tiling."""

CASE_PARAMETERS = (dict(tokens=1, epsilon=1e-5), dict(tokens=91, epsilon=1e-5),
                   dict(tokens=127, epsilon=0.125))
TOLERANCES = ((0.015625, 0.008),)


def sample(torch, torch_npu, *, tokens, epsilon):
    rng = torch.Generator().manual_seed(317)
    hidden, residual, gamma = (torch.randn(shape, generator=rng).bfloat16()
                               for shape in ((tokens, 2048), (tokens, 2048), (2048,)))
    summed = hidden.float() + residual.float()
    result = (summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + epsilon)).bfloat16() * gamma
    device = tuple(torch_npu.npu_format_cast(value.npu(), 2) for value in (hidden, residual, gamma))
    return device, dict(epsilon=epsilon), result
