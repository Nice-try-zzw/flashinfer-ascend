"""Assemble the rank-local prolog from CATLASS and Ascend C stages."""

from dataclasses import dataclass

from flashinfer.jit.tensor_adapter import package_tensor_runner
from flashinfer.runtime import SchemaError


def _input_norm(hidden, residual, gamma, eps):
    import torch
    import torch_npu

    unit_gamma = torch.ones(gamma.shape, device=gamma.device, dtype=torch.float32)
    normalized, _, _ = torch_npu.npu_add_rms_norm(
        hidden.float(), residual.float(), unit_gamma, epsilon=eps,
    )
    # The AR golden rounds the normalized values before applying gamma.
    return normalized.to(hidden.dtype) * gamma


def _rope_frequencies(cos, sin):
    # Decode supplies two entries per pair. Its golden uses the even entry.
    stride = cos.shape[-1] // 32
    return tuple(
        frequency[:, ::stride].repeat_interleave(2, dim=-1)[:, None, :]
        for frequency in (cos, sin)
    )


def _rotate(values, cos, sin):
    import torch_npu

    values_f32 = values.float().contiguous()
    rotated = torch_npu.npu_rotary_mul(values_f32, cos, sin, rotary_mode="interleave")
    return rotated.to(values.dtype)


def _cann_postprocess(q, packed_a, packed_kv, cos, sin, prefix_k, prefix_v, k, v):
    import torch

    tokens, heads, head_size = q.shape
    content_size = head_size - 64
    key_tail = packed_a[:, -64:]
    cos_full, sin_full = _rope_frequencies(cos, sin)
    q_tail = q[..., content_size:]
    qk_tails = torch.cat((q_tail, key_tail.unsqueeze(1)), dim=1)
    q_rotated, key_rotated = _rotate(qk_tails, cos_full, sin_full).split((heads, 1), dim=1)
    q_tail.copy_(q_rotated)

    prefix = prefix_k.shape[0]
    if prefix:
        k[:prefix].copy_(prefix_k)
        v[:prefix].copy_(prefix_v)
    key_content, value = packed_kv.view(tokens, heads, content_size + head_size).split(
        (content_size, head_size), dim=-1,
    )
    k[prefix:, :, :content_size].copy_(key_content)
    k[prefix:, :, content_size:].copy_(key_rotated.expand(-1, heads, -1))
    v[prefix:].copy_(value)


@dataclass(frozen=True)
class MlaQkvPrologRunner:
    project: object
    postprocess: object = None
    input_norm: object = None
    latent: object = None
    kv_epilogue: object = None

    def __call__(
        self, hidden, weight_a, weight_q_b, weight_kv_b, gamma_q, gamma_kv, cos, sin,
        prefix_k, prefix_v, residual, gamma_input, q, k, v, *, eps_input, eps_q, eps_kv,
    ):
        import torch_npu

        if (self.latent is None or self.kv_epilogue is None
                or (residual is not None and self.input_norm is None)):
            if torch_npu.npu.is_current_stream_capturing():
                raise SchemaError(
                    "MLA Prolog capture requires the Latent and KV-B MIX AOT packages "
                    "and the Input RMSNorm AOT package when residual is supplied"
                )

        if residual is not None:
            if self.input_norm is None:
                hidden = _input_norm(hidden, residual, gamma_input, eps_input)
            else:
                normalized = hidden.new_empty(hidden.shape)
                self.input_norm(hidden, residual, gamma_input, normalized, epsilon=eps_input)
                hidden = normalized

        tokens = q.shape[0]
        q_width = gamma_q.numel()
        kv_width = gamma_kv.numel()
        rope_size = weight_a.shape[0] - q_width - kv_width

        packed_a = hidden.new_empty((tokens, weight_a.shape[0]))
        if self.latent is not None:
            q_norm = hidden.new_empty((tokens, q_width))
            kv_norm = hidden.new_empty((tokens, kv_width))
            self.latent(hidden, weight_a, gamma_q, gamma_kv, packed_a, q_norm, kv_norm,
                        eps_q=eps_q, eps_kv=eps_kv)
        else:
            self.project(hidden, weight_a, packed_a)
            q_latent, kv_latent, _ = packed_a.split((q_width, kv_width, rope_size), dim=-1)
            q_norm, _ = torch_npu.npu_rms_norm(q_latent.contiguous(), gamma_q, epsilon=eps_q)
            kv_norm, _ = torch_npu.npu_rms_norm(kv_latent.contiguous(), gamma_kv, epsilon=eps_kv)

        self.project(q_norm, weight_q_b, q.view(tokens, -1))
        has_prefix = prefix_k.shape[0] != 0
        optional_k = prefix_k if has_prefix else None
        optional_v = prefix_v if has_prefix else None
        if self.kv_epilogue is not None:
            self.kv_epilogue(kv_norm, weight_kv_b, q, packed_a, cos, sin, optional_k, optional_v, q, k, v)
            return

        packed_kv = hidden.new_empty((tokens, weight_kv_b.shape[0]))
        self.project(kv_norm, weight_kv_b, packed_kv)
        if self.postprocess is None:
            _cann_postprocess(q, packed_a, packed_kv, cos, sin, prefix_k, prefix_v, k, v)
        else:
            self.postprocess(q, packed_a, packed_kv, cos, sin, optional_k, optional_v, q, k, v)


def make_runner(module, spec, recipe):
    from flashinfer.ascendc import load_contract
    from flashinfer.jit.discovery import AotMissingError, get_op_package_index
    from flashinfer.operators.implementation import implementation_entries

    project = package_tensor_runner(module, recipe, spec=spec)
    available = {record["kernel_id"] for record in implementation_entries()}
    index = get_op_package_index()

    def companion(name, implementation="native"):
        kernel_id = f"ascendc/attention/mla_qkv_prolog_{name}/{implementation}/{spec.target_soc}"
        if kernel_id not in available:
            return None
        descriptor, stage_recipe, stage_spec = load_contract(kernel_id)
        try:
            match = index.find(stage_spec, descriptor=descriptor, target_soc=spec.target_soc)
        except AotMissingError:
            return None
        # The normal AOT activation already registered matching peers.
        return package_tensor_runner(match.load(), stage_recipe, spec=stage_spec)

    return MlaQkvPrologRunner(
        project, companion("postprocess"), companion("input_norm"),
        companion("latent", "catlass"), companion("kv_epilogue", "catlass"),
    )
