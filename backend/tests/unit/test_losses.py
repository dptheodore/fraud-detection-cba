import pytest
import torch

from fraud_cba.models.losses import focal_loss, weighted_bce


def batch():
    torch.manual_seed(0)
    return torch.randn(1000), (torch.rand(1000) < 0.1).float()


def test_focal_loss_without_focus_is_exactly_the_weighted_loss():
    logits, target = batch()
    assert torch.equal(
        focal_loss(logits, target, gamma=0.0, pos_weight=233.5), weighted_bce(logits, target, 233.5)
    )


def test_focal_loss_without_focus_has_exactly_the_weighted_gradients():
    logits, target = batch()
    a, b = logits.clone().requires_grad_(), logits.clone().requires_grad_()
    focal_loss(a, target, 0.0, 233.5).backward()
    weighted_bce(b, target, 233.5).backward()
    assert a.grad is not None and b.grad is not None
    assert torch.equal(a.grad, b.grad)


def test_focal_loss_is_lin_et_al_up_to_a_constant():
    logits, target = batch()
    alpha, gamma = 0.25, 2.0
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    lin = (alpha_t * (1 - p_t).pow(gamma) * ce).mean()
    ours = focal_loss(logits, target, gamma, alpha / (1 - alpha))
    assert (1 - alpha) * ours.item() == pytest.approx(lin.item(), rel=1e-5)


def test_focal_loss_turns_down_easy_examples():
    target = torch.tensor([1.0, 1.0])
    logits = torch.tensor([4.0, -1.0])  # confidently right, and wrong
    easy, hard = (focal_loss(logits[i : i + 1], target[i : i + 1], 2.0, 1.0).item() for i in range(2))
    plain_easy, plain_hard = (
        focal_loss(logits[i : i + 1], target[i : i + 1], 0.0, 1.0).item() for i in range(2)
    )
    assert easy / hard < plain_easy / plain_hard / 100


def test_focal_loss_has_gradients():
    logits = torch.zeros(4, requires_grad=True)
    focal_loss(logits, torch.tensor([1.0, 0.0, 1.0, 0.0]), 2.0, 9.0).backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
