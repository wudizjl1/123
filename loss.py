import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Set, Dict, List

def one_hot(labels: torch.Tensor, num_classes: int, ignore_index: int = 255) -> torch.Tensor:
    B, H, W = labels.shape
    mask = (labels != ignore_index)
    out = labels.new_zeros((B, num_classes, H, W), dtype=torch.float32)
    valid = labels.clone()
    valid[~mask] = 0
    out.scatter_(1, valid.unsqueeze(1), 1.0)
    out = out * mask.unsqueeze(1)
    return out


def boundary_from_labels_torch(labels: torch.Tensor, width: int = 3, ignore_index: int = 255) -> torch.Tensor:
    # 4邻域差异 + maxpool 膨胀
    B, H, W = labels.shape
    mask = (labels != ignore_index)

    def shift_and_diff(y, dy, dx):
        y2 = F.pad(y, (1, 1, 1, 1), mode='replicate')
        y_shift = y2[:, 1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]
        d = (y != y_shift) & mask & (y_shift != ignore_index)
        return d

    edges = shift_and_diff(labels, 1, 0) | shift_and_diff(labels, -1, 0) | \
            shift_and_diff(labels, 0, 1) | shift_and_diff(labels, 0, -1)
    edges = edges.float().unsqueeze(1)  # B,1,H,W

    if width > 1:
        pad = width // 2
        edges = F.max_pool2d(edges, kernel_size=width, stride=1, padding=pad)

    return edges.clamp(0, 1)


class DiceLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        # logits: B,C,H,W; targets: B,H,W
        C = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        tgt_1h = one_hot(targets, C, self.ignore_index)

        dims = (0, 2, 3)
        inter = torch.sum(probs * tgt_1h, dims)
        card = torch.sum(probs + tgt_1h, dims)
        dice = (2. * inter + self.smooth) / (card + self.smooth)
        return 1.0 - dice.mean()


class CombinedSegLoss(nn.Module):
    """
    L = CE_reweighted + λ_dice * Dice + λ_edge * (BCE_edge + λ_edgedice * Dice_edge)
    - reweighted: 对小目标像素与边界像素额外加权
    - 小目标类别集合根据数据集设定（Cityscapes/UAVid）
    """
    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = 255,
        dice_weight: float = 0.5,
        edge_weight: float = 1.0,
        edge_dice_weight: float = 0.5,
        edge_width: int = 3,
        boost_small: float = 1.3,
        boost_boundary: float = 1.1,
        dataset: str = 'uavid'
    ):
        super().__init__()
        self.num_classes = num_classes
        self.class_weights = class_weights
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight
        self.edge_weight = edge_weight
        self.edge_dice_weight = edge_dice_weight
        self.edge_width = edge_width
        self.boost_small = boost_small
        self.boost_boundary = boost_boundary

        # 小目标类集合
        ds = dataset.lower()
        if ds == 'uavid' or num_classes == 8:
            # UAVid: 建议关注 moving/static car 人等（按你的标签ID调整）
            self.small_classes: Set[int] = {5, 6, 7}
        elif ds == 'cityscapes' and num_classes == 5:
            # 5 类 Cityscapes：只对前景小目标加权
            # 2: small_vehicle, 3: non_motor, 4: pedestrian
            self.small_classes: Set[int] = {3, 4}

        else:
            # Cityscapes: pole(5)/traffic light(6)/traffic sign(7)/person(11)/rider(12)/
            # car(13)/truck(14)/bus(15)/motorcycle(17)/bicycle(18) — 可按你映射调整
            self.small_classes: Set[int] = {5, 6, 7, 11, 12, 17, 18}

        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index, reduction='none')
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.dice = DiceLoss(ignore_index=ignore_index)

    def forward(self, outputs, targets: torch.Tensor):
        if isinstance(outputs, dict):
            seg_logits = outputs['seg']
            edge_logits = outputs.get('edge', None)
        else:
            seg_logits = outputs
            edge_logits = None

        B, C, H, W = seg_logits.shape
        valid = (targets != self.ignore_index)

        # 合并小目标和边界计算，避免重复遍历
        with torch.no_grad():
            # 一次性计算所有需要的mask
            small_mask = torch.zeros_like(targets, dtype=torch.bool)
            for cid in self.small_classes:
                small_mask |= (targets == cid)

            # 只在需要边界监督时才计算边界
            if edge_logits is not None and self.edge_weight > 0:
                boundary = boundary_from_labels_torch(targets, width=self.edge_width,
                                                      ignore_index=self.ignore_index).squeeze(1) > 0.5
                edge_tgt = boundary.unsqueeze(1).float()
            else:
                boundary = torch.zeros_like(targets, dtype=torch.bool)
                edge_tgt = None

            weight_map = torch.ones_like(targets, dtype=torch.float32)
            weight_map[small_mask] *= self.boost_small
            weight_map[boundary] *= self.boost_boundary
            weight_map = weight_map * valid.float()

        # CE损失
        ce_per_pix = self.ce(seg_logits, targets)
        ce_loss = (ce_per_pix * weight_map).sum() / (valid.float() * weight_map).sum().clamp_min(1.0)

        # Dice损失
        dice_loss = self.dice(seg_logits, targets)

        total = ce_loss + self.dice_weight * dice_loss

        # 边界监督（复用之前计算的edge_tgt）
        if edge_logits is not None and edge_tgt is not None and self.edge_weight > 0:
            edge_valid = valid.unsqueeze(1).float()
            pos = (edge_tgt * edge_valid).sum()
            neg = ((1 - edge_tgt) * edge_valid).sum()
            pos_weight = (neg + 1e-6) / (pos + 1e-6)

            bce_edge = self.bce(edge_logits, edge_tgt)
            bce_edge = torch.where(edge_tgt > 0.5, bce_edge * pos_weight, bce_edge)
            bce_edge = (bce_edge * edge_valid).sum() / edge_valid.sum().clamp_min(1.0)

            edge_prob = torch.sigmoid(edge_logits)
            inter = (edge_prob * edge_tgt * edge_valid).sum()
            card = ((edge_prob + edge_tgt) * edge_valid).sum()
            dice_edge = 1.0 - (2 * inter + 1.0) / (card + 1.0)

            total = total + self.edge_weight * (bce_edge + self.edge_dice_weight * dice_edge)

        return total



class Mask2FormerInstanceLoss(nn.Module):
    """
    简化版 Mask2Former 实例分割损失：
      - 匹配方式：对每个 GT 实例，用 (cls_cost + dice_cost) 贪心选一个 query
      - 分类：带背景类的 CE，0 为背景，其余为前景类 (1~num_classes-1)
      - mask：BCE + Dice
    """
    def __init__(
        self,
        num_classes: int,
        cls_weight: float = 1.0,
        mask_bce_weight: float = 1.0,
        mask_dice_weight: float = 1.0,
        num_points: int = 1024,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.mask_bce_weight = mask_bce_weight
        self.mask_dice_weight = mask_dice_weight
        self.num_points = num_points

    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        outputs:
          pred_logits: [B, Q, C]
          pred_masks:  [B, Q, H, W]
        targets: 长度为 B 的 list，每个元素:
          {
            'labels': [K_i], 取值范围 1~C-1 (前景类，不含0),
            'masks':  [K_i, H, W] bool 或 0/1
          }
        """
        pred_logits = outputs["pred_logits"]  # [B,Q,C]
        pred_masks = outputs["pred_masks"]    # [B,Q,H,W]

        B, Q, C = pred_logits.shape
        _, _, H, W = pred_masks.shape

        total_cls_loss = 0.0
        total_mask_loss = 0.0
        total_gt = 0

        for b in range(B):
            tgt = targets[b]
            gt_labels: torch.Tensor = tgt["labels"].long()   # [K]
            gt_masks: torch.Tensor = tgt["masks"].float()    # [K,H,W]

            K = gt_labels.numel()
            if K == 0:
                # 没有前景实例，暂时跳过（也可以加背景正则，但先简单处理）
                continue

            pl = pred_logits[b]   # [Q,C]
            pm = pred_masks[b]    # [Q,H,W]
            if gt_masks.numel() > 0 and gt_masks.shape[-2:] != pm.shape[-2:]:
                gt_masks = F.interpolate(gt_masks.unsqueeze(1), size=pm.shape[-2:], mode="nearest").squeeze(1)

            # ---------- 计算代价矩阵 [K,Q] ----------
            # 1) 分类 cost: - p(class)
            p_cls = pl.softmax(-1)  # [Q,C]
            cls_prob = p_cls[:, gt_labels]  # [Q,K]
            cls_cost = -cls_prob.permute(1, 0)  # [K,Q]

            # 2) mask dice cost：点采样近似（替代全像素 flatten + matmul）
            Qn, Hn, Wn = pm.shape
            HW = Hn * Wn
            P = min(self.num_points, HW)
            idx = torch.randint(0, HW, (P,), device=pm.device)

            pm_flat = pm.view(Qn, -1)  # [Q,HW] logits（不做全图 sigmoid）
            gt_flat = gt_masks.view(K, -1)  # [K,HW] 0/1

            pm_s = pm_flat[:, idx].sigmoid()  # [Q,P]
            gt_s = gt_flat[:, idx]  # [K,P]

            inter = gt_s @ pm_s.t()  # [K,Q]
            gt_sum = gt_s.sum(dim=1, keepdim=True)  # [K,1]
            pm_sum = pm_s.sum(dim=1, keepdim=True).t()  # [1,Q]

            dice = (2 * inter + 1.0) / (gt_sum + pm_sum + 1.0)
            dice_cost = 1.0 - dice  # [K,Q]

            cost = cls_cost + dice_cost

            # ---------- 贪心匹配：每个 GT 选一个 query ----------
            used_queries = set()
            matches = []  # (k,q)

            for k in range(K):
                # 每个 GT 实例选 cost 最小、且未被占用的 query
                costs_k = cost[k].clone()
                for _ in range(Q):
                    q = int(costs_k.argmin().item())
                    if q not in used_queries:
                        used_queries.add(q)
                        matches.append((k, q))
                        break
                    else:
                        costs_k[q] = 1e9  # 屏蔽已用 query

            if len(matches) == 0:
                continue

            # ---------- 计算损失 ----------
            for k, q in matches:
                # 分类损失
                # 我们假定 pl 的第0类是背景，1~C-1 是前景类别；gt_labels[k] 在 1~C-1 之间
                cls_tgt = gt_labels[k].clamp(0, C - 1).unsqueeze(0)  # [1]
                cls_pred = pl[q].unsqueeze(0)                        # [1,C]
                cls_loss = F.cross_entropy(cls_pred, cls_tgt)

                # mask BCE + Dice
                logits_q_s = pm_flat[q, idx]  # [P]  logits
                gm_k_s = gt_flat[k, idx]  # [P]  0/1

                bce = F.binary_cross_entropy_with_logits(logits_q_s, gm_k_s)

                pm_q_s = logits_q_s.sigmoid()  # [P]
                inter = (pm_q_s * gm_k_s).sum()
                union = pm_q_s.sum() + gm_k_s.sum()
                dice_l = 1.0 - (2 * inter + 1.0) / (union + 1.0)

                total_cls_loss += cls_loss
                total_mask_loss += (bce * self.mask_bce_weight + dice_l * self.mask_dice_weight)
                total_gt += 1

        if total_gt == 0:
            # 所有 batch 都没有前景实例，就返回 0（也可以返回很小的正则损失）
            return pred_logits.sum() * 0.0

        avg_cls = total_cls_loss / total_gt
        avg_mask = total_mask_loss / total_gt

        loss = self.cls_weight * avg_cls + avg_mask
        return loss
