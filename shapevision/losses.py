"""Losses. Boxes are (x_centre, y_centre, w, h) in image units (0..1), as in shapes.py.

detection_loss = cls_weight * cross-entropy
               + l1_weight  * smooth-L1(beta)              (baseline: 1 * CE + 5 * smooth-L1, beta 0.05)
               + iou_weight * {1 - IoU | GIoU loss | DIoU loss}
IoU-type losses (all differentiable; eps keeps every division finite):
  IoU  loss = 1 - IoU
  GIoU loss = 1 - IoU + (|C| - |A u B|) / |C|      C = smallest box enclosing both (Rezatofighi et al., 2019)
  DIoU loss = 1 - IoU + d^2 / c^2                  d = centre distance, c = diagonal of C (Zheng et al., 2020)
distillation_loss (Hinton et al., 2015): KL divergence between temperature-softened class
distributions (x T^2) plus smooth-L1 between the student's and the teacher's boxes.
"""
import torch
import torch.nn.functional as F

DEFAULT_LOSS = {'cls_weight': 1.0, 'l1_weight': 5.0, 'beta': 0.05, 'iou_type': None, 'iou_weight': 0.0}


def loss_config(cfg=None):
    unknown = set(cfg or {}) - set(DEFAULT_LOSS)
    if unknown:
        raise KeyError(f'unknown loss option(s): {sorted(unknown)}')
    out = dict(DEFAULT_LOSS)
    out.update(cfg or {})
    return out


def cxcywh_to_xyxy(b):
    """(xc, yc, w, h) -> (x1, y1, x2, y2); differentiable."""
    xc, yc, w, h = b.unbind(-1)
    return torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], -1)


def iou_terms(p, t, eps=1e-7):
    """IoU, union, and width/height of the enclosing box, for predicted p and true t (..., 4)."""
    a, b = cxcywh_to_xyxy(p), cxcywh_to_xyxy(t)
    iw = (torch.minimum(a[..., 2], b[..., 2]) - torch.maximum(a[..., 0], b[..., 0])).clamp(min=0)
    ih = (torch.minimum(a[..., 3], b[..., 3]) - torch.maximum(a[..., 1], b[..., 1])).clamp(min=0)
    inter = iw * ih
    union = p[..., 2] * p[..., 3] + t[..., 2] * t[..., 3] - inter
    iou = inter / (union + eps)
    cw = torch.maximum(a[..., 2], b[..., 2]) - torch.minimum(a[..., 0], b[..., 0])
    ch = torch.maximum(a[..., 3], b[..., 3]) - torch.minimum(a[..., 1], b[..., 1])
    return iou, union, cw, ch


def iou_loss(p, t, kind='giou', eps=1e-7):
    """Mean IoU-type loss over the batch: kind in {'iou', 'giou', 'diou'}."""
    iou, union, cw, ch = iou_terms(p, t, eps)
    if kind == 'iou':
        loss = 1 - iou
    elif kind == 'giou':
        area_c = cw * ch
        loss = 1 - iou + (area_c - union) / (area_c + eps)
    elif kind == 'diou':
        d2 = (p[..., 0] - t[..., 0]) ** 2 + (p[..., 1] - t[..., 1]) ** 2
        loss = 1 - iou + d2 / (cw ** 2 + ch ** 2 + eps)
    else:
        raise ValueError(f'unknown IoU loss {kind!r}')
    return loss.mean()


def detection_loss(logits, box, y, b, cfg):
    """Total loss and its parts. With the default cfg this is exactly the loss of baseline.py:
    F.cross_entropy(c, y) + 5 * F.smooth_l1_loss(b, B, beta=0.05)."""
    cfg = loss_config(cfg)
    ce = F.cross_entropy(logits, y)
    total = ce if cfg['cls_weight'] == 1 else cfg['cls_weight'] * ce
    parts = {'cls': ce.detach()}
    if cfg['l1_weight'] > 0:
        sl1 = F.smooth_l1_loss(box, b, beta=cfg['beta'])
        total = total + cfg['l1_weight'] * sl1
        parts['smooth_l1'] = sl1.detach()
    if cfg['iou_type'] and cfg['iou_weight'] > 0:
        il = iou_loss(box, b, cfg['iou_type'])
        total = total + cfg['iou_weight'] * il
        parts[cfg['iou_type']] = il.detach()
    return total, parts


def distillation_loss(logits, box, t_logits, t_box, cfg):
    """Knowledge-distillation terms added to the ground-truth loss.
    cfg: T (temperature), alpha_cls (weight of the soft-label KL term), alpha_box (weight of the
    smooth-L1 term towards the teacher's boxes), beta (smooth-L1 transition, default 0.05)."""
    T = cfg.get('T', 4.0)
    kd = F.kl_div(F.log_softmax(logits / T, 1), F.softmax(t_logits / T, 1), reduction='batchmean') * T * T
    box_kd = F.smooth_l1_loss(box, t_box, beta=cfg.get('beta', 0.05))
    total = cfg.get('alpha_cls', 1.0) * kd + cfg.get('alpha_box', 5.0) * box_kd
    return total, {'kd_cls': kd.detach(), 'kd_box': box_kd.detach()}
