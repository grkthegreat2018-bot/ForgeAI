"""Regression test: activate(quantize=None) must truly restore bf16 execution.

Bug: quantization REPLACES module objects (nn.Linear -> quantized module),
which restructures parameter names. The old tensor-only snapshot could not
restore them — the model kept executing quantized kernels forever.
"""
import torch
import torch.nn as nn

from forge.engine.engine_activation import _ActivationMixin


class _FakeQuantLinear(nn.Module):
    """Stands in for a quantized replacement module: different class,
    different parameter structure (packed/scales instead of weight)."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.packed = nn.Parameter(torch.zeros(4, 4))
        self.scales = nn.Parameter(torch.ones(2))
        self.in_features = lin.in_features
        self.out_features = lin.out_features

    def forward(self, x):
        return x @ torch.zeros(self.in_features, self.out_features, device=x.device)


class _Harness(_ActivationMixin):
    def __init__(self, model):
        self.model = model
        self._log_lines = []

    def _log(self, msg, level="info"):
        self._log_lines.append(msg)

    def _clear_cuda_cache(self):
        pass


def _tiny_model():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(32, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
    )
    return model


def test_restore_swaps_original_modules_back():
    model = _tiny_model()
    h = _Harness(model)

    # reference output before "quantization"
    x = torch.randn(2, 32)
    ref = model(x)
    orig_w0 = model[0].weight.clone()

    h._save_original_weights()
    assert len(h._original_modules) == 2

    # simulate a quantizer that replaces every Linear with a packed module
    model[0] = _FakeQuantLinear(model[0])
    model[2] = _FakeQuantLinear(model[2])
    param_names = {n for n, _ in model.named_parameters()}
    assert not any("weight" in n for n in param_names), "quantized replacement should restructure params"

    # restore: original module objects must come back, weights bit-exact
    h._restore_original_weights()
    assert type(model[0]) is nn.Linear
    assert type(model[2]) is nn.Linear
    assert torch.equal(model[0].weight, orig_w0)
    assert torch.allclose(model(x), ref, atol=0), "forward output must match pre-quantization exactly"


def test_restore_without_quantize_preserves_behavior():
    model = _tiny_model()
    h = _Harness(model)
    h._save_original_weights()
    torch.manual_seed(7)
    x = torch.randn(3, 32)
    ref = model(x).clone()
    h._restore_original_weights()
    assert type(model[0]) is nn.Linear
    assert torch.allclose(model(x), ref, atol=0), "unquantized restore must be a behavioral no-op"
