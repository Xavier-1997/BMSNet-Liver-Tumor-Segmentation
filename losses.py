import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps=1e-6):
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    numerator = 2 * (prob * target).sum(dims) + eps
    denominator = prob.sum(dims) + target.sum(dims) + eps
    return (1 - numerator / denominator).mean()


def segmentation_loss(logits, target, bce_weight=1.0):
    return dice_loss(logits, target) + bce_weight * F.binary_cross_entropy_with_logits(
        logits, target
    )


def boundary_target(mask, radius=1):
    """Morphological inner boundary: mask - erosion(mask)."""
    k = 2 * radius + 1
    eroded = -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=radius)
    return (mask - eroded).clamp_(0, 1)


def boundary_loss(boundary_logits_list, target, radius=1):
    target_boundary = boundary_target(target, radius)
    losses = [
        F.binary_cross_entropy_with_logits(logits, target_boundary)
        for logits in boundary_logits_list
    ]
    return torch.stack(losses).mean()


def hard_region_loss(logits, target, eps=1e-6, clip=(0.5, 2.0)):
    """Prediction-driven HRL; difficulty weights are detached from autograd."""
    prob = torch.sigmoid(logits)
    pt = target * prob + (1 - target) * (1 - prob)
    difficulty = (1 - pt).detach()
    weights = (difficulty + eps) / (difficulty.mean(dim=(1, 2, 3),
                                                     keepdim=True) + eps)
    weights = weights.clamp(*clip)
    return (-(weights * torch.log(pt.clamp_min(eps)))).mean()


def bmsnet_loss(outputs, target, bce_weight=1.0,
                boundary_weight=1.0, hard_weight=1.0):
    l_seg = segmentation_loss(outputs["logits"], target, bce_weight)
    l_boundary = boundary_loss(outputs["boundary_logits"], target)
    l_hard = hard_region_loss(outputs["logits"], target)
    total = l_seg + boundary_weight * l_boundary + hard_weight * l_hard
    return total, {
        "seg": l_seg.detach(),
        "boundary": l_boundary.detach(),
        "hard": l_hard.detach(),
    }
