import os

import math
import argparse
import json
from datetime import datetime
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler
from tqdm import tqdm
from sam2.build_sam import build_sam2
from sam2.modeling.sam2_base import SAM2Base
from decoder import  Mask2FormerHead
from loss import  Mask2FormerInstanceLoss
import time
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

# ==============================
# LoRA 实现
# ==============================
class LoRALayer(nn.Module):
    """LoRA层：W' = W + B A"""
    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,      # 0.0~0.05
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # 冻结原始权重
        self.weight = original_layer.weight
        self.weight.requires_grad = False
        self.bias = original_layer.bias
        if self.bias is not None:
            self.bias.requires_grad = False

        # LoRA 可训练参数
        self.lora_A = nn.Parameter(torch.zeros(rank, original_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(original_layer.out_features, rank))

        # dropout（训练时有效，推理时自动关闭）
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始前向
        origin = F.linear(x, self.weight, self.bias)

        # LoRA 前向：用两个 F.linear让 PyTorch 自动融合 kernel
        if self.rank > 0:
            # x -> [B, L, in_features]
            lora_adjust = F.linear(
                F.linear(self.dropout(x), self.lora_A),   # (B, L, in) @ (r, in).T -> (B, L, r)
                self.lora_B                                      # (B, L, r) @ (out, r).T -> (B, L, out)
            ) * self.scaling
            return origin + lora_adjust

        return origin

import re
def inject_lora_to_model(model: nn.Module, rank: int = 8, alpha: int = 16, dropout=0.0,
                         target_names: Optional[list] = None,
                         lora_last_n: Optional[int] = None,):
    """向模型注入 LoRA 层"""
    if target_names is None:
        target_names = ['attn.qkv', ]#'attn.proj'

    replaced = 0
    block_pat = re.compile(r'(?:^|\.)(?:trunk\.)?(?:blocks|layers)\.(\d+)\.')

    max_block_idx = None
    if lora_last_n is not None:
        idxs = []
        for n, _ in model.named_modules():
            m = block_pat.search(n)
            if m:
                idxs.append(int(m.group(1)))
        if idxs:
            max_block_idx = max(idxs)


    def inject_recursive(module, prefix=''):
        nonlocal replaced
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if any(t in full_name for t in target_names):
                    if lora_last_n is not None and max_block_idx is not None:
                        m = block_pat.search(full_name)
                        if m:
                            idx = int(m.group(1))
                            if idx < (max_block_idx - lora_last_n + 1):
                                continue
                    setattr(module, name, LoRALayer(child, rank=rank, alpha=alpha))
                    replaced += 1
                    # print(f"  注入LoRA: {full_name}")
            else:
                inject_recursive(child, full_name)

    inject_recursive(model)
    print(f"总共注入 {replaced} 个 LoRA 线性层")

# ============================================================================
# 模型定义
# ============================================================================


class LoRAImageEncoder(nn.Module):
    """SAM2 图像编码器 + LoRA（冻结原权重，仅训练 LoRA）"""
    def __init__(self, sam2_model: SAM2Base, lora_rank: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.image_encoder = sam2_model.image_encoder

        # 冻结编码器参数
        for p in self.image_encoder.parameters():
            p.requires_grad = False

        print("\n正在注入 LoRA 层到编码器 ...")
        inject_lora_to_model(self.image_encoder, rank=lora_rank, alpha=lora_alpha, dropout=0.0, lora_last_n=6,   )
        self._print_trainable_params()

    def _print_trainable_params(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"\n参数统计: 可训练 {trainable:,} / 总计 {total:,} ({trainable/total*100:.2f}%)")

    def forward(self, x: torch.Tensor):
        out = self.image_encoder(x)
        if isinstance(out, dict):
            feat = out.get('vision_features', None)
            if feat is None:
                feat = out.get('image_embed', None)
            if feat is None:
                raise ValueError(f"无法从编码器输出中提取特征; 可用键: {list(out.keys())}")
            return feat
        return out


# ==============================
# 日志接口
# ==============================

class SimpleLogger:
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, 'training.log')
        self.metrics = {}
        with open(self.log_file, 'w', encoding='utf-8') as f:
            f.write(f"Training started at {datetime.now()}\n")
            f.write("=" * 60 + "\n\n")

    def add_scalar(self, tag: str, value: float, step: int):
        if tag not in self.metrics:
            self.metrics[tag] = []
        self.metrics[tag].append({'step': step, 'value': value})

    def flush(self):
        with open(self.log_file, 'a', encoding='utf-8') as f:
            for tag, values in self.metrics.items():
                if values:
                    last = values[-1]
                    f.write(f"{tag}: {last['value']:.6f} (step {last['step']})\n")
        self.metrics = {}

    def close(self):
        self.flush()
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(f"\nTraining finished at {datetime.now()}\n")


def create_logger(log_dir: str):
    if TENSORBOARD_AVAILABLE:
        print("使用 TensorBoard 记录日志")
        return SummaryWriter(log_dir)
    else:
        print("使用简单日志记录器")
        return SimpleLogger(log_dir)

# ============================================================================
# 训练器
# ============================================================================
class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.num_classes = args.num_classes
        self.output_dir = args.output_dir

        # 构建 SAM2
        print("\n加载 SAM2 模型 ...")
        sam2_model = build_sam2(args.sam2_config, args.sam2_checkpoint, device=args.device)

        # 模型: 编码器(LoRA) + DeepLabV3+ 解码头
        self.encoder = LoRAImageEncoder(sam2_model, args.lora_rank, args.lora_alpha).to(self.device)
        # 语义分割
        # self.seg_head = DeepLabV3PlusHead(num_classes=args.num_classes).to(self.device)
        #实例分割
        self.seg_head = Mask2FormerHead(
            in_channels=args.encoder_dim,
            num_classes=args.num_classes,   # 0:背景,1~4:大/小/非机/行人
            num_queries=args.num_queries,
            hidden_dim=256,
            nheads=8,
            num_layers=3,
        ).to(self.device)


        # 优化器 & 调度
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler('cuda', enabled=(self.device == 'cuda'))

        # 损失
        self.criterion = None

        # 记录
        self.best_miou = 0.0
        self.train_history = {
            'train_loss': [],
            'val_loss': [],
            'val_miou': [],
            'val_ious': [],
            'learning_rates': []
        }

    def setup(self, class_weights: Optional[torch.Tensor] = None):
        # 参数组: LoRA 与 解码头不同学习率
        lora_params = [p for p in self.encoder.parameters() if p.requires_grad]
        dec_params = list(self.seg_head.parameters())

        self.optimizer = torch.optim.AdamW(
            [
                {'params': lora_params, 'lr': self.args.lr},
                {'params': dec_params, 'lr': self.args.lr * 10.0}
            ],
            weight_decay=self.args.weight_decay
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.args.num_epochs, eta_min=self.args.lr * 0.01
        )

        if class_weights is not None:
            class_weights = class_weights.to(self.device)

        # 组合损失：CE(类权重 + 小目标/边界重权) + Dice + 边界(BCE+Dice)
        self.criterion = Mask2FormerInstanceLoss(
            num_classes=self.num_classes,
            cls_weight=1.0,
            mask_bce_weight=1.0,
            mask_dice_weight=1.0,
        ).to(self.device)


        print("\n✓ 训练器设置完成")

    def train_epoch(self, dataloader, epoch: int, writer):
        self.encoder.train()
        self.seg_head.train()

        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{self.args.num_epochs} [Train]")

        for batch_idx, batch in enumerate(pbar):
            t0 = time.time()

            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['label'].to(self.device, non_blocking=True)  # 仍然拿来做 mIoU 指标
            inst_masks = batch['inst_masks']   # list[Tensor[K_i,H,W]]
            inst_labels = batch['inst_labels'] # list[Tensor[K_i]]

            total_inst = sum(m.shape[0] for m in inst_masks)

            # 构造实例 targets 列表
            targets = []
            for m, l in zip(inst_masks, inst_labels):
                targets.append({
                    'masks': m.to(self.device, non_blocking=True),
                    'labels': l.to(self.device, non_blocking=True),
                })

            t1 = time.time()

            with torch.amp.autocast(device_type='cuda' if self.device == 'cuda' else 'cpu',
                                    enabled=(self.device == 'cuda')):
                features = self.encoder(images)
                outputs = self.seg_head(features, target_size=None)
                loss = self.criterion(outputs, targets)

            # 反向
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            t2 = time.time()
            if batch_idx % 100 == 0:
                print(f"[DEBUG] iter={batch_idx} total_inst={total_inst} data={t1 - t0:.2f}s, fwd+bwd={t2 - t1:.2f}s")

            total_loss += loss.item()
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })

            # 日志
            if writer is not None:
                global_step = epoch * len(dataloader) + batch_idx
                writer.add_scalar('Train/Loss', loss.item(), global_step)
                writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], global_step)

        avg_loss = total_loss / max(1, len(dataloader))
        self.train_history['train_loss'].append(avg_loss)
        self.train_history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
        return avg_loss

    @torch.no_grad()
    def validate(self, dataloader, epoch: int, writer):
        self.encoder.eval()
        self.seg_head.eval()

        total_loss = 0.0
        confmat = np.zeros((self.num_classes, self.num_classes), dtype=np.float64)
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{self.args.num_epochs} [Val]")

        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['label'].to(self.device, non_blocking=True)
            inst_masks = batch['inst_masks']
            inst_labels = batch['inst_labels']

            targets = []
            for m, l in zip(inst_masks, inst_labels):
                targets.append({
                    'masks': m.to(self.device, non_blocking=True),
                    'labels': l.to(self.device, non_blocking=True),
                })

            features = self.encoder(images)
            outputs = self.seg_head(features, target_size=labels.shape[1:])
            loss = self.criterion(outputs, targets)
            total_loss += loss.item()

            # 将实例预测转为像素级语义预测，用于 mIoU
            with torch.no_grad():
                pred_semantic = self.instance_to_semantic(
                    outputs,
                    target_size=labels.shape[1:],   # (H,W)
                    score_thresh=0.5,
                    mask_thresh=0.5,
                )   # [B,H,W], 值在 0~num_classes-1

            preds = pred_semantic.cpu().numpy()
            trues = labels.cpu().numpy()



            for pred, true in zip(preds, trues):
                mask = true != 255
                if mask.sum() == 0:
                    continue
                confmat += self._fast_hist(true[mask].flatten(), pred[mask].flatten(), self.num_classes)

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / max(1, len(dataloader))
        miou, ious = self._compute_miou(confmat)

        self.train_history['val_loss'].append(avg_loss)
        self.train_history['val_miou'].append(miou)
        self.train_history['val_ious'].append(ious.tolist())

        if writer is not None:
            writer.add_scalar('Val/Loss', avg_loss, epoch)
            writer.add_scalar('Val/mIoU', miou, epoch)
            for i, iou in enumerate(ious):
                writer.add_scalar(f'Val/IoU_class_{i}', iou, epoch)
            if hasattr(writer, 'flush'):
                writer.flush()

        return miou, ious

    from typing import Tuple, Dict
    def instance_to_semantic(
        self,
        outputs: Dict[str, torch.Tensor],
        target_size: Tuple[int, int],
        score_thresh: float = 0.5,
        mask_thresh: float = 0.5,
    ) -> torch.Tensor:
        """
        将实例预测 (pred_logits, pred_masks) 恢复成像素级语义图:
          - 对每个 query 取类别 argmax 和置信度
          - 丢弃预测为背景(0)或置信度过低的 query
          - 对保留下来的 query 的 mask 二值化，叠加时用置信度做 max-pooling
        返回:
          pred_semantic: [B,H,W], long, 0~num_classes-1
        """
        pred_logits = outputs["pred_logits"]  # [B,Q,C]
        pred_masks = outputs["pred_masks"]    # [B,Q,H,W]
        B, Q, C = pred_logits.shape
        H, W = target_size

        prob_cls = pred_logits.softmax(-1)    # [B,Q,C]
        prob_masks = pred_masks.sigmoid()     # [B,Q,H,W]

        pred_semantic_list = []

        for b in range(B):
            cls_score, cls_label = prob_cls[b].max(dim=-1)   # [Q], [Q]
            masks_b = prob_masks[b]                          # [Q,H,W]

            # 初始化为全背景
            sem_map = torch.zeros((H, W), dtype=torch.long, device=pred_logits.device)
            score_map = torch.zeros((H, W), dtype=torch.float32, device=pred_logits.device)

            for q in range(Q):
                c_id = int(cls_label[q].item())
                c_score = float(cls_score[q].item())

                if c_id == 0:
                    continue
                if c_score < score_thresh:
                    continue

                mask_q = (masks_b[q] > mask_thresh)  # [H,W] bool
                # 只在当前 query 置信度比已有大时覆盖
                update = mask_q & (c_score > score_map)
                sem_map[update] = c_id
                score_map[update] = c_score

            pred_semantic_list.append(sem_map)

        pred_semantic = torch.stack(pred_semantic_list, dim=0)  # [B,H,W]
        return pred_semantic


    @staticmethod
    def _fast_hist(label_true, label_pred, n_class):
        mask = (label_true >= 0) & (label_true < n_class)
        hist = np.bincount(n_class * label_true[mask].astype(int) + label_pred[mask],
                           minlength=n_class ** 2).reshape(n_class, n_class)
        return hist

    @staticmethod
    def _compute_miou(confusion_matrix: np.ndarray):
        ious = np.diag(confusion_matrix) / (
            confusion_matrix.sum(axis=1) +
            confusion_matrix.sum(axis=0) -
            np.diag(confusion_matrix) + 1e-6
        )
        miou = np.nanmean(ious)
        return miou, ious

    def save_checkpoint(self, epoch: int, miou: float, is_best: bool = False):
        ckpt_dir = os.path.join(self.output_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        checkpoint = {
            'epoch': epoch,
            'args': vars(self.args),
            'encoder_state_dict': self.encoder.state_dict(),
            'seg_head_state_dict': self.seg_head.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'miou': miou,
            'best_miou': self.best_miou,
            'train_history': self.train_history
        }

        latest = os.path.join(ckpt_dir, 'latest.pth')
        torch.save(checkpoint, latest)
        if is_best:
            best = os.path.join(ckpt_dir, 'best.pth')
            torch.save(checkpoint, best)
            print(f"  ✓ 保存最佳模型 (mIoU: {miou:.4f})")

        if (epoch + 1) % self.args.save_interval == 0:
            epoch_path = os.path.join(ckpt_dir, f'epoch_{epoch + 1}.pth')
            torch.save(checkpoint, epoch_path)

    def save_training_history(self):
        path = os.path.join(self.output_dir, 'training_history.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.train_history, f, indent=2, ensure_ascii=False)
        print(f"  ✓ 训练历史保存至: {path}")

    def profile_train_step(self, dataloader, num_iters: int = 10, warmup: int = 1):
        """
        对训练步骤做性能 profiling，用于测算每一步的时间开销。
        - dataloader: 一般传训练集 dataloaders['train']
        - num_iters:   统计多少个正式 iter（不含 warmup）
        - warmup:      前多少步只做热身，不计入统计
        """
        assert num_iters > 0
        assert warmup >= 0

        self.encoder.train()
        self.seg_head.train()

        print(f"\n[PROFILE] 开始 profiling: warmup={warmup}, num_iters={num_iters}")

        it = iter(dataloader)

        data_times = []
        fwd_times = []
        bwd_times = []
        inst_counts = []

        total_steps = warmup + num_iters

        for step in range(total_steps):
            t0 = time.time()

            try:
                batch = next(it)
            except StopIteration:
                it = iter(dataloader)
                batch = next(it)

            # ==========================
            # 1) data -> device & targets 构造
            # ==========================
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['label'].to(self.device, non_blocking=True)

            inst_masks_list = batch.get('inst_masks', None)
            inst_labels_list = batch.get('inst_labels', None)

            targets = []
            total_inst = 0

            if inst_masks_list is not None and inst_labels_list is not None:
                for m, l in zip(inst_masks_list, inst_labels_list):
                    # m: [K_i, H, W]  bool / 0-1
                    # l: [K_i]
                    m = m.to(self.device, non_blocking=True).float()
                    l = l.to(self.device, non_blocking=True).long()
                    total_inst += m.shape[0]
                    targets.append({'masks': m, 'labels': l})
            else:
                # 兼容老版本（只做语义分割）
                for _ in range(images.size(0)):
                    targets.append({'masks': torch.zeros(0, 1, 1, device=self.device),
                                    'labels': torch.zeros(0, device=self.device, dtype=torch.long)})

            torch.cuda.synchronize()
            t1 = time.time()

            # ==========================
            # 2) forward
            # ==========================
            with torch.amp.autocast(
                    device_type='cuda' if self.device == 'cuda' else 'cpu',
                    enabled=(self.device == 'cuda')
            ):
                features = self.encoder(images)
                outputs = self.seg_head(features, target_size=None)
                loss = self.criterion(outputs, targets)

            torch.cuda.synchronize()
            t2 = time.time()

            # ==========================
            # 3) backward + optimizer step
            # ==========================
            self.optimizer.zero_grad(set_to_none=True)

            if hasattr(self, 'scaler') and isinstance(self.scaler, torch.amp.GradScaler):
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            torch.cuda.synchronize()
            t3 = time.time()

            data_t = t1 - t0
            fwd_t = t2 - t1
            bwd_t = t3 - t2

            # 打印每一步（包含 warmup）
            print(
                f"[PROFILE] iter={step:03d} "
                f"total_inst={total_inst:3d} | "
                f"data={data_t:.3f}s, fwd={fwd_t:.3f}s, bwd={bwd_t:.3f}s, "
                f"loss={loss.item():.4f}"
            )

            # 只有过了 warmup 之后才加入统计
            if step >= warmup:
                data_times.append(data_t)
                fwd_times.append(fwd_t)
                bwd_times.append(bwd_t)
                inst_counts.append(total_inst)

        # ==========================
        # 汇总统计
        # ==========================
        if len(data_times) > 0:
            avg_data = sum(data_times) / len(data_times)
            avg_fwd = sum(fwd_times) / len(fwd_times)
            avg_bwd = sum(bwd_times) / len(bwd_times)
            avg_inst = sum(inst_counts) / len(inst_counts)
            avg_step = avg_data + avg_fwd + avg_bwd

            print("\n[PROFILE] 统计结果（不含 warmup）")
            print(f"  平均实例数/step: {avg_inst:.1f}")
            print(f"  data:  {avg_data:.4f} s")
            print(f"  fwd:   {avg_fwd:.4f} s")
            print(f"  bwd:   {avg_bwd:.4f} s")
            print(f"  total: {avg_step:.4f} s/step  (~ {avg_step / 60:.2f} min/step)")
            print(f"  预计每个 epoch (steps={len(dataloader)}): "
                  f"{len(dataloader) * avg_step / 60:.2f} 分钟")

        print("[PROFILE] profiling 结束\n")


# ==============================
# 输出/配置工具
# ==============================

def setup_output_dir(base_dir: str, exp_name: Optional[str] = None) -> str:
    if exp_name is None:
        exp_name = f'exp_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    out_dir = os.path.join(base_dir, exp_name)
    os.makedirs(os.path.join(out_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'logs'), exist_ok=True)
    return out_dir


def save_config(args, output_dir: str):
    path = os.path.join(output_dir, 'config.json')
    cfg = vars(args).copy()
    cfg.pop('class_weights', None)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"✓ 配置保存至: {path}")


def print_args(args):
    print("\n" + "=" * 60)
    print("训练配置")
    print("=" * 60)
    for k, v in vars(args).items():
        if k != 'class_weights':
            print(f"  {k:.<30} {v}")
    print("=" * 60 + "\n")


# ==============================
# 参数
# ==============================

def parse_args():
    parser = argparse.ArgumentParser(description='SAM2 + LoRA + DeepLabV3+ 训练脚本')

    # 数据
    parser.add_argument('--dataset', type=str, default='cityscapes', choices=['uavid', 'cityscapes'])
    parser.add_argument('--data_root', type=str, default='../data/cityscapes')#uavid_v1.5_official_release
    parser.add_argument('--num_classes', type=int, default=5, help='uavid:8, cityscapes:19-5')
    parser.add_argument('--image_size', type=int, default=1024)
    parser.add_argument('--use_video', action='store_true')
    parser.add_argument('--video_sample_rate', type=int, default=5)

    #实例分割
    parser.add_argument('--encoder_dim', type=int, default=256, help='编码器输出通道数（features 的 C_in）')
    parser.add_argument('--num_queries', type=int, default=100, help='Mask2Former 实例查询数')

    # SAM2
    parser.add_argument('--sam2_config', type=str, default=r'G:\SAM\sam2-main\sam2\configs\sam2.1\sam2.1_hiera_b+.yaml')
    parser.add_argument('--sam2_checkpoint', type=str, default=r'G:\SAM\sam2-main\checkpoints\sam2.1_hiera_base_plus.pt')

    # LoRA
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)



    # 训练
    parser.add_argument('--batch_size', type=int, default=6)
    parser.add_argument('--num_epochs', type=int, default=120)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=8)

    # 输出
    parser.add_argument('--output_dir', type=str, default='./output')
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--save_interval', type=int, default=10, help='模型保存间隔')

    # 其它
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=str, default=None)
    #时间
    parser.add_argument("--profile_only", action="store_true", help="只做若干个 iteration 的计时分析，不进行完整训练")
    parser.add_argument("--profile_iters", type=int, default=50, help="profile 阶段运行多少个 iteration")

    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA 不可用，自动切换为 CPU")
        args.device = 'cpu'
    return args


# ==============================
# 主流程
# ==============================

def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 输出目录
    args.output_dir = setup_output_dir(args.output_dir, args.exp_name)
    print_args(args)
    save_config(args, args.output_dir)

    # 数据加载
    print(f"\n[1/5] 加载数据集: {args.dataset.upper()} ...")
    if args.dataset == 'uavid':

        import data_loader.uavid_1 as uavid
        dataloaders = uavid.create_dataloaders(
            root_dir=args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            crop_size=(args.image_size, args.image_size),
            use_video=args.use_video,
            video_sample_rate=args.video_sample_rate,
            use_fixed_resize=False
         )
        print("\n计算类别权重 ...")
        class_weights = uavid.compute_class_weights(args.data_root, num_samples=50)

    elif args.dataset == 'cityscapes':

        import data_loader.cityscapes as cts
        from torch.utils.data import DataLoader

        train_set = cts.CityscapesDataset(
            root_dir=args.data_root,
            split='train',
            crop_size=(args.image_size, args.image_size),
            use_scale_jitter=False, scale_range=(0.8, 1.2),#等比缩放
            use_rotate=True, rotate_prob=0.3, rotate_max_deg=10.0,#旋转
            use_hflip= True, hflip_prob= 0.2,#水平翻转
            crop_mode_ratio=(0.8, 0.1, 0.1),#裁剪模式
            use_occlusion=True, occlusion_prob=0.2, occlusion_shapes=(2, 5), occlusion_size=(32,96),#遮盖
            use_copy_paste=False,  copy_paste_prob=0.15, paste_inst_per_img=(2, 5), paste_scale_range=(0.7, 1.3),#粘贴实例
            use_retry=False, small_ratio_thresh=0.005, retry_prob=0.2, max_retry=5,#重试
            # 可自行按需开关
        )
        val_set = cts.CityscapesDataset(
            root_dir=args.data_root,
            split='val'
        )

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=True, prefetch_factor=2,
                                  collate_fn=cts.instance_collate_fn,)



        val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)

        dataloaders = {'train': train_loader, 'val': val_loader}

        print("\n计算类别权重 ...")
        class_weights = cts.compute_class_weights(train_loader, num_classes=args.num_classes)
    else:
        raise ValueError(f"不支持的数据集: {args.dataset}")

    print(f"类别权重: {class_weights}")
    args.class_weights = class_weights

    # 训练器
    print("\n[2/5] 创建训练器 ...")
    trainer = Trainer(args)
    trainer.setup(class_weights=class_weights)

    if args.profile_only:
        print("\n[Profile]计时分析")
        trainer.profile_train_step(dataloaders['train'], num_iters=20, warmup=2)
        return

    # 恢复
    start_epoch = 0
    if args.resume:
        print(f"\n[3/5] 从检查点恢复: {args.resume}")
        ckpt = torch.load(args.resume, map_location=args.device)
        trainer.encoder.load_state_dict(ckpt['encoder_state_dict'])
        trainer.seg_head.load_state_dict(ckpt['seg_head_state_dict'])
        trainer.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        trainer.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        trainer.best_miou = ckpt.get('best_miou', 0.0)
        print(f"✓ 恢复至 epoch {start_epoch}")
    else:
        print("\n[3/5] 从头开始训练")

    # 训练
    print("\n[4/5] 开始训练 ...")
    log_dir = os.path.join(args.output_dir, 'logs')
    writer = create_logger(log_dir)

    interrupted = False

    try:
        for epoch in range(start_epoch, args.num_epochs):
            print(f"\n{'=' * 60}\nEpoch {epoch + 1}/{args.num_epochs}\n{'=' * 60}")
            train_loss = trainer.train_epoch(dataloaders['train'], epoch, writer)
            print(f"训练损失: {train_loss:.4f}")

            trainer.scheduler.step()

            current_miou = 0.0
            is_best = False

            need_validate = (
                    epoch < 20 or
                    (epoch + 1) % 3 == 0 or
                    epoch >= args.num_epochs - 5
            )

            if need_validate:
                miou, ious = trainer.validate(dataloaders['val'], epoch, writer)
                current_miou = miou
                print(f"验证 mIoU: {miou:.4f}")
                for i, iou in enumerate(ious):
                    print(f"  Class {i}: {iou:.4f}")

                is_best = miou > trainer.best_miou
                if is_best:
                    trainer.best_miou = miou

            else:
                print("跳过验证")
            trainer.save_checkpoint(epoch, current_miou, is_best)

    except KeyboardInterrupt:
        interrupted = True
        trainer.save_checkpoint(epoch, 0.0, False)
        print("\n训练被中断")

    # 收尾
    print("\n[5/5] 保存训练结果 ...")
    trainer.save_training_history()
    writer.close()

    if interrupted:
        print("训练被用户中断!")
        print(f"已训练到 Epoch {epoch + 1}")
    else:
        print("训练完成!")

    print(f"最佳 mIoU: {trainer.best_miou:.4f}")
    print(f"结果保存在: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
