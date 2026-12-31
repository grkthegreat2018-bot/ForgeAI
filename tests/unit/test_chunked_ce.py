"""Gradient correctness test: chunked CE must match naive CE within fp tolerance."""
import torch
import torch.nn.functional as F

from forge.training.chunked_ce import chunked_cross_entropy


def test_loss_matches_naive():
    torch.manual_seed(0)
    N, d, vocab = 300, 64, 512
    hidden = torch.randn(N, d, dtype=torch.float32)
    weight = torch.randn(vocab, d, dtype=torch.float32) * 0.05
    targets = torch.randint(0, vocab, (N,))
    naive = F.cross_entropy((hidden @ weight.t()).float(), targets)
    chunked = chunked_cross_entropy(hidden, weight, targets, chunk=64)
    assert abs(naive.item() - chunked.item()) < 1e-4, (naive.item(), chunked.item())


def test_gradients_match_naive():
    torch.manual_seed(0)
    N, d, vocab = 256, 48, 384
    for chunk in (32, 64, 256):
        h1 = torch.randn(N, d, dtype=torch.float32, requires_grad=True)
        w1 = torch.randn(vocab, d, dtype=torch.float32, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        targets = torch.randint(0, vocab, (N,))
        loss1 = F.cross_entropy(h1 @ w1.t(), targets)
        loss1.backward()
        loss2 = chunked_cross_entropy(h2, w2, targets, chunk=chunk)
        loss2.backward()
        dh = (h1.grad - h2.grad).abs().max().item()
        dw = (w1.grad - w2.grad).abs().max().item()
        scale = h1.grad.abs().max().item()
        assert dh < max(1e-4, scale * 1e-3), f'chunk{chunk} hidden grad diff {dh}'
        assert dw < 1e-4, f'chunk{chunk} weight grad diff {dw}'
        assert abs(loss1.item() - loss2.item()) < 1e-4


def test_non_multiple_chunk():
    torch.manual_seed(1)
    N, d, vocab = 100, 32, 128
    hidden = torch.randn(N, d, requires_grad=True)
    weight = (torch.randn(vocab, d) * 0.1).requires_grad_(True)
    targets = torch.randint(0, vocab, (N,))
    loss = chunked_cross_entropy(hidden, weight, targets, chunk=64)  # 64+36 uneven
    loss.backward()
    assert hidden.grad is not None and weight.grad is not None
    assert torch.isfinite(hidden.grad).all()
    assert torch.isfinite(weight.grad).all()


def test_bf16_inputs():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip('cuda only')
    torch.manual_seed(0)
    N, d, vocab = 512, 128, 1024
    hidden = torch.randn(N, d, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    weight = (torch.randn(vocab, d, dtype=torch.bfloat16, device='cuda') * 0.05).requires_grad_(True)
    targets = torch.randint(0, vocab, (N,), device='cuda')
    loss = chunked_cross_entropy(hidden, weight, targets, chunk=128)
    loss.backward()
    assert torch.isfinite(hidden.grad.float()).all()
    assert torch.isfinite(weight.grad.float()).all()
    assert loss.item() > 0


if __name__ == '__main__':
    test_loss_matches_naive()
    test_gradients_match_naive()
    test_non_multiple_chunk()
    test_bf16_inputs()
    print('all chunked-ce tests pass')
