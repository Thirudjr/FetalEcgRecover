import torch


def pearson_loss(recon, target, mask=None, eps=1e-8):
    """
    Per-lead Pearson correlation loss, as defined in Eq. (1) of ECGrecover
    (Lence et al., KDD '25): L_Pearson = (1/L) * sum_l (1 - r_l), where r_l is the
    Pearson correlation coefficient between the reconstructed and original signal
    for lead l. Averaged over the batch.

    Args:
        recon, target: (B, C, L) tensors.
        mask: optional (B, C, L) binary tensor; when given, the correlation for each
            (batch, lead) pair is computed only over masked (reconstructed) positions.
    Returns:
        scalar loss tensor, in [0, 2].
    """
    if mask is None:
        r = recon
        t = target
        r_mean = r.mean(dim=-1, keepdim=True)
        t_mean = t.mean(dim=-1, keepdim=True)
        r_c = r - r_mean
        t_c = t - t_mean
        numerator = (r_c * t_c).sum(dim=-1)
        denom = torch.sqrt((r_c ** 2).sum(dim=-1) * (t_c ** 2).sum(dim=-1) + eps)
        corr = numerator / (denom + eps)
    else:
        count = mask.sum(dim=-1).clamp(min=1.0)
        r_mean = (recon * mask).sum(dim=-1) / count
        t_mean = (target * mask).sum(dim=-1) / count
        r_c = (recon - r_mean.unsqueeze(-1)) * mask
        t_c = (target - t_mean.unsqueeze(-1)) * mask
        numerator = (r_c * t_c).sum(dim=-1)
        denom = torch.sqrt((r_c ** 2).sum(dim=-1) * (t_c ** 2).sum(dim=-1) + eps)
        corr = numerator / (denom + eps)

    return (1.0 - corr).mean()


def ecgrecover_loss(recon, target, mask, alpha=0.1, unmasked_weight=0.5):
    """
    Composite objective from ECGrecover Eq. (1): L = L_MSE + alpha * L_Pearson,
    computed on the masked (reconstructed) region. An auxiliary MSE term on the
    unmasked (visible) region is also added, weighted by `unmasked_weight`, mirroring
    the training setup used for the transformer foundation encoder so both models are
    optimized under comparable conditions.

    Args:
        recon, target: (B, C, L) tensors.
        mask: (B, C, L) binary tensor, 1 = masked/reconstructed, 0 = visible.
        alpha: weight for the Pearson term (default 0.1, as tuned in the paper).
        unmasked_weight: weight for the auxiliary visible-region MSE term.
    Returns:
        total_loss, mse_masked, pearson_masked (all scalar tensors) for logging.
    """
    sq_diff = (recon - target) ** 2
    mse_masked = (sq_diff * mask).sum() / mask.sum().clamp(min=1.0)
    pearson_masked = pearson_loss(recon, target, mask=mask)

    total_loss = mse_masked + alpha * pearson_masked

    if unmasked_weight > 0:
        unmasked_mask = 1.0 - mask
        mse_unmasked = (sq_diff * unmasked_mask).sum() / unmasked_mask.sum().clamp(min=1.0)
        total_loss = total_loss + unmasked_weight * mse_unmasked

    return total_loss, mse_masked.detach(), pearson_masked.detach()
