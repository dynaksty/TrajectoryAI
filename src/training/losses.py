import torch.nn.functional as F


def trajectory_loss(pred, truth, lateral_weight, huber_beta):
    error = F.smooth_l1_loss(pred, truth, reduction="none", beta=huber_beta)
    return (error[..., 0] + lateral_weight * error[..., 1]).mean() / (1 + lateral_weight)
