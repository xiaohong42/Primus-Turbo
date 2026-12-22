###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``swiglu_with_probs_backward`` / ``geglu_with_probs_backward``: the backward kernels of ``swiglu_with_probs`` /
``geglu_with_probs``, as public ops."""

import pytest
import torch

from primus_turbo.pytorch.ops.activation import (
    geglu_with_probs,
    geglu_with_probs_backward,
    swiglu_with_probs,
    swiglu_with_probs_backward,
)

OPS = {
    "swiglu": (swiglu_with_probs, swiglu_with_probs_backward),
    "geglu": (geglu_with_probs, geglu_with_probs_backward),
}


def _row_mask(num_tokens, device):
    """Rows left out: a scattered quarter, and a tail as an over-sized dispatch buffer has; row 0 is kept."""
    gen = torch.Generator().manual_seed(num_tokens)
    mask = (torch.rand(num_tokens, generator=gen) > 0.25).to(torch.int64)
    mask[max(1, num_tokens * 7 // 8) :] = 0
    mask[0] = 1
    return mask.to(device)


# One token; Qwen3-30B-A3B's expert width (768) over an odd token count; 3-D x with 2-D probs.
@pytest.mark.parametrize("x_shape", [(1, 256), (333, 1536), (2, 64, 4096)])
@pytest.mark.parametrize("act", ["swiglu", "geglu"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_row_mask", [False, True])
@pytest.mark.parametrize("clamp_limit", [None, 1.0])
def test_matches_autograd_bitwise(x_shape, act, dtype, with_row_mask, clamp_limit):
    forward, backward = OPS[act]
    device = "cuda"
    torch.manual_seed(0)
    x = torch.randn(x_shape, dtype=dtype, device=device, requires_grad=True)
    probs = torch.rand(x_shape[:-1], dtype=torch.float32, device=device, requires_grad=True)
    num_tokens = probs.numel()
    row_mask = _row_mask(num_tokens, device) if with_row_mask else None

    out = forward(x, probs, row_mask, clamp_limit=clamp_limit)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    grad_x, grad_probs = backward(grad_out, x.detach(), probs.detach(), row_mask, clamp_limit)

    assert grad_x.shape == x.shape and grad_x.dtype == x.dtype
    assert grad_probs.shape == probs.shape and grad_probs.dtype == torch.float32
    # Either path leaves the rows of grad_x that row_mask drops unwritten.
    kept = slice(None) if row_mask is None else row_mask.bool()
    assert torch.equal(grad_x.view(num_tokens, -1)[kept], x.grad.view(num_tokens, -1)[kept])
    assert torch.equal(grad_probs.view(-1)[kept], probs.grad.view(-1)[kept])


def _valid_args():
    return dict(
        grad_out=torch.zeros(8, 16, dtype=torch.bfloat16, device="cuda"),
        x=torch.zeros(8, 32, dtype=torch.bfloat16, device="cuda"),
        probs=torch.zeros(8, dtype=torch.float32, device="cuda"),
        row_mask=torch.ones(8, dtype=torch.int64, device="cuda"),
        clamp_limit=1.0,
    )


@pytest.mark.parametrize("backward", [swiglu_with_probs_backward, geglu_with_probs_backward])
def test_accepts_the_valid_arguments(backward):
    grad_x, grad_probs = backward(**_valid_args())
    assert grad_x.shape == (8, 32) and grad_probs.shape == (8,)


@pytest.mark.parametrize("backward", [swiglu_with_probs_backward, geglu_with_probs_backward])
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda v: dict(x=v["x"][:, :31]), id="x-odd-width"),
        pytest.param(lambda v: dict(x=torch.cat([v["x"], v["x"]], 1)[:, :32]), id="x-not-contiguous"),
        pytest.param(lambda v: dict(grad_out=v["grad_out"][:7]), id="grad-out-rows"),
        pytest.param(lambda v: dict(grad_out=v["grad_out"].unsqueeze(0)), id="grad-out-3d"),
        pytest.param(lambda v: dict(grad_out=v["grad_out"].half()), id="grad-out-dtype"),
        pytest.param(lambda v: dict(grad_out=v["grad_out"].t().contiguous().t()), id="grad-out-strided"),
        pytest.param(lambda v: dict(probs=v["probs"].bfloat16()), id="probs-dtype"),
        pytest.param(lambda v: dict(probs=v["probs"][:7]), id="probs-count"),
        pytest.param(lambda v: dict(clamp_limit=0.0), id="clamp-zero"),
        pytest.param(lambda v: dict(clamp_limit=-1.0), id="clamp-negative"),
        pytest.param(lambda v: dict(row_mask=v["row_mask"].int()), id="row-mask-dtype"),
        pytest.param(lambda v: dict(row_mask=v["row_mask"].view(2, 4)), id="row-mask-2d"),
        pytest.param(lambda v: dict(row_mask=v["row_mask"][:7]), id="row-mask-count"),
        pytest.param(lambda v: dict(row_mask=v["row_mask"].cpu()), id="row-mask-cpu"),
    ],
)
def test_rejects_bad_inputs(backward, bad):
    args = _valid_args()
    args.update(bad(args))
    with pytest.raises(ValueError, match=backward.__name__):
        backward(**args)


def test_cpu_tensors_are_rejected():
    grad_out = torch.zeros(8, 16, dtype=torch.bfloat16)
    x = torch.zeros(8, 32, dtype=torch.bfloat16)
    for backward in (swiglu_with_probs_backward, geglu_with_probs_backward):
        with pytest.raises(ValueError, match="CUDA"):
            backward(grad_out, x, torch.zeros(8))
