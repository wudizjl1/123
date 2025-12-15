"""
Cityscapes dataloader for 5-class **instance segmentation**:

  0: background
  1: big_vehicle   (truck, bus, train)
  2: small_vehicle (car)
  3: non_motor     (rider, motorcycle, bicycle)
  4: pedestrian    (person)

Train:
  - scale jitter (0.5~2.0)
  - rotate (±10°)
  - random / target-aware / boundary-aware crop to crop_size
  - optional occlusion (label=255, instanceIds=0)
Val/Test:
  - full image, no augmentation
"""

import os
import cv2
import math
import torch
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from PIL import Image as PILImage
from typing import Tuple, Dict, List, Optional

CITYSCAPES_ROOT = r'G:\SAM\sam2-main\data\cityscapes'


# ---------------------- 工具函数 ---------------------- #

def _normalize_img_tensor(t: torch.Tensor) -> torch.Tensor:
    """ImageNet mean/std 归一化，SAM 系模型常用配置"""
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=t.dtype, device=t.device)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=t.dtype, device=t.device)
    return (t - mean.view(-1, 1, 1)) / std.view(-1, 1, 1)


def _resize_all(
    image: np.ndarray,
    label: np.ndarray,
    inst: np.ndarray,
    scale: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    image_r = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    label_r = cv2.resize(label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    inst_r = cv2.resize(inst, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return image_r, label_r, inst_r


def _rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )


def _rotate_label(label: np.ndarray, angle: float, border_value: int) -> np.ndarray:
    # label / instanceIds 共用，区别只在 border_value
    h, w = label.shape[:2]
    center = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        label, M, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value
    )


def _pad_to_min_size_all(
    image: np.ndarray,
    label: np.ndarray,
    inst: np.ndarray,
    min_h: int,
    min_w: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    if pad_h == 0 and pad_w == 0:
        return image, label, inst

    image_p = cv2.copyMakeBorder(
        image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
    )
    label_p = cv2.copyMakeBorder(
        label, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255
    )
    inst_p = cv2.copyMakeBorder(
        inst, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0
    )
    return image_p, label_p, inst_p


def _random_crop_all(
    image: np.ndarray,
    label: np.ndarray,
    inst: np.ndarray,
    crop_h: int,
    crop_w: int,
    center_yx: Optional[Tuple[int, int]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    if h < crop_h or w < crop_w:
        image, label, inst = _pad_to_min_size_all(image, label, inst, crop_h, crop_w)
        h, w = image.shape[:2]

    if center_yx is None:
        y = random.randint(0, h - crop_h)
        x = random.randint(0, w - crop_w)
    else:
        cy, cx = center_yx
        y = max(0, min(cy - crop_h // 2, h - crop_h))
        x = max(0, min(cx - crop_w // 2, w - crop_w))

    y2 = y + crop_h
    x2 = x + crop_w
    return image[y:y2, x:x2], label[y:y2, x:x2], inst[y:y2, x:x2]


def _boundary_map(label: np.ndarray, width: int = 3) -> np.ndarray:
    hdiff = (label != np.roll(label, 1, axis=0))
    wdiff = (label != np.roll(label, 1, axis=1))
    edges = (hdiff | wdiff).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, width))
    edges = cv2.dilate(edges, kernel, iterations=1)
    return edges


def _target_density(label: np.ndarray) -> np.ndarray:
    # 所有前景像素密度为 1，其余 0
    dens = (label > 0).astype(np.float32)
    if dens.sum() < 1:
        dens[:] = 1.0
    return dens


def _density_center_sample(
    dens: np.ndarray,
    crop_h: int,
    crop_w: int
) -> Tuple[int, int]:
    H, W = dens.shape
    prob = dens.astype(np.float64)
    prob[~np.isfinite(prob)] = 0.0
    prob[prob < 0.0] = 0.0

    ph = crop_h // 2
    pw = crop_w // 2
    if H - 2 * ph <= 0 or W - 2 * pw <= 0:
        return H // 2, W // 2

    # 只能在能放下裁剪窗口的区域采样
    prob[:ph, :] = 0.0
    prob[-ph:, :] = 0.0
    prob[:, :pw] = 0.0
    prob[:, -pw:] = 0.0

    s = float(prob.sum())
    if not np.isfinite(s) or s <= 0.0:
        prob[ph:H - ph, pw:W - pw] = 1.0
        s = float(prob.sum())
    if not np.isfinite(s) or s <= 0.0:
        return H // 2, W // 2

    probs = (prob / s).reshape(-1)
    probs = np.clip(probs, 0.0, None)
    s2 = float(probs.sum())
    if not np.isfinite(s2) or s2 <= 0.0:
        return H // 2, W // 2
    probs /= s2

    idx = np.random.choice(probs.size, p=probs)
    cy, cx = np.unravel_index(idx, (H, W))
    return int(cy), int(cx)


def _apply_occlusion_all(
    image: np.ndarray,
    label: np.ndarray,
    inst: np.ndarray,
    num_shapes: int,
    size_range: Tuple[int, int] = (32, 96)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    for _ in range(num_shapes):
        sh = random.randint(size_range[0], size_range[1])
        sw = random.randint(size_range[0], size_range[1])
        y = random.randint(0, max(0, h - sh))
        x = random.randint(0, max(0, w - sw))
        image[y:y+sh, x:x+sw] = 0          # 遮挡像素
        label[y:y+sh, x:x+sw] = 255        # ignore
        inst[y:y+sh, x:x+sw] = 0           # 清掉实例
    return image, label, inst


# ---------------------- 数据集主体 ---------------------- #

class CityscapesDataset(Dataset):
    """
    Cityscapes dataloader for **5-class instance segmentation**.
    """

    # 5 类名称
    CLASSES_5 = [
        'background', 'big_vehicle', 'small_vehicle', 'non_motor', 'pedestrian'
    ]

    # labelId -> 5-class id
    LABELID_TO_FIVECLS = {
        24: 4,  # person        -> pedestrian
        25: 3,  # rider         -> non_motor
        26: 2,  # car           -> small_vehicle
        27: 1,  # truck         -> big_vehicle
        28: 1,  # bus           -> big_vehicle
        31: 1,  # train         -> big_vehicle
        32: 3,  # motorcycle    -> non_motor
        33: 3,  # bicycle       -> non_motor
    }

    # 小目标类别（所有前景都当“小类”来提升采样概率）
    SMALL_CLASS_IDS = {1, 2, 3, 4}

    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        # 几何相关
        crop_size: Tuple[int, int] = (1024, 1024),
        use_scale_jitter: bool = True,
        scale_range: Tuple[float, float] = (0.5, 2.0),
        use_hflip: bool = True,
        hflip_prob: float = 0.5,
        use_rotate: bool = True,
        rotate_prob: float = 0.3,
        rotate_max_deg: float = 10.0,
        # 裁剪模式
        crop_mode_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        small_ratio_thresh: float = 0.01,
        use_retry: bool = True,
        retry_prob: float = 0.3,
        max_retry: int = 3,
        # copy-paste
        use_copy_paste: bool = False,
        copy_paste_prob: float = 0.15,
        paste_inst_per_img: Tuple[int, int] = (2, 5),
        paste_scale_range: Tuple[float, float] = (0.7, 1.3),
        # 遮挡
        use_occlusion: bool = False,
        occlusion_prob: float = 0.2,
        occlusion_shapes: Tuple[int, int] = (2, 5),
        occlusion_size: Tuple[int, int] = (32, 96),
        # 颜色增强
        use_color_aug: bool = False,
        # 是否返回 meta
        return_meta: bool = False,
    ):
        self.root_dir = root_dir
        self.split = split
        self.crop_h, self.crop_w = crop_size
        self.use_scale_jitter = use_scale_jitter and (split == 'train')
        self.scale_range = scale_range
        self.use_hflip = use_hflip and (split == 'train')
        self.hflip_prob = hflip_prob
        self.use_rotate = use_rotate and (split == 'train')
        self.rotate_prob = rotate_prob
        self.rotate_max_deg = rotate_max_deg

        self.crop_mode_ratio = crop_mode_ratio
        self.small_ratio_thresh = small_ratio_thresh
        self.use_retry = use_retry
        self.retry_prob = retry_prob
        self.max_retry = max_retry


        self.use_copy_paste = False
        self.copy_paste_prob = copy_paste_prob
        self.paste_inst_per_img = paste_inst_per_img
        self.paste_scale_range = paste_scale_range

        self.use_occlusion = use_occlusion and (split == 'train')
        self.occlusion_prob = occlusion_prob
        self.occlusion_shapes = occlusion_shapes
        self.occlusion_size = occlusion_size

        self.use_color_aug = use_color_aug and (split == 'train')
        self.return_meta = return_meta

        # 路径
        self.images_dir = os.path.join(root_dir, 'leftImg8bit', split)
        self.labels_dir = os.path.join(root_dir, 'gtFine', split)

        self.image_label_pairs: List[Tuple[str, str]] = []
        self.instance_paths: Dict[str, str] = {}
        self._collect_files()

        mode_str = "训练" if split == 'train' else split
        print(f"Cityscapes[{mode_str}] 样本数: {len(self.image_label_pairs)}")

    def _collect_files(self):
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"图像目录不存在: {self.images_dir}")
        if not os.path.exists(self.labels_dir):
            raise FileNotFoundError(f"标注目录不存在: {self.labels_dir}")

        for city in sorted(os.listdir(self.images_dir)):
            city_img_dir = os.path.join(self.images_dir, city)
            city_label_dir = os.path.join(self.labels_dir, city)
            if not os.path.isdir(city_img_dir):
                continue
            for img_name in sorted(os.listdir(city_img_dir)):
                if not img_name.endswith('_leftImg8bit.png'):
                    continue
                img_path = os.path.join(city_img_dir, img_name)
                label_name = img_name.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                label_path = os.path.join(city_label_dir, label_name)
                inst_name = img_name.replace('_leftImg8bit.png', '_gtFine_instanceIds.png')
                inst_path = os.path.join(city_label_dir, inst_name)
                if not os.path.exists(label_path):
                    print(f"警告: 缺少标签 {label_path}")
                    continue
                self.image_label_pairs.append((img_path, label_path))
                if os.path.exists(inst_path):
                    self.instance_paths[img_path] = inst_path

    def _encode_label_5cls(self, label_id_img: np.ndarray) -> np.ndarray:
        """labelIds -> 5 类 trainId，其他全部当作背景(0)"""
        h, w = label_id_img.shape
        label = np.zeros((h, w), dtype=np.uint8)  # 默认背景 0
        for lid, cid in self.LABELID_TO_FIVECLS.items():
            label[label_id_img == lid] = cid
        return label

    def __len__(self):
        return len(self.image_label_pairs)

    def _choose_crop_mode(self) -> str:
        r = random.random()
        if r < self.crop_mode_ratio[0]:
            return 'random'
        elif r < self.crop_mode_ratio[0] + self.crop_mode_ratio[1]:
            return 'target'
        else:
            return 'boundary'

    def _build_instances_from_instance_ids(
        self,
        label_5: np.ndarray,
        inst_ids: np.ndarray,
        min_area: int = 16
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从官方 instanceIds 构造实例 mask & 类别：
          - 只保留我们 5 类中的前景类别
          - area < min_area 的实例会被过滤
        返回:
          inst_masks: [K, H, W] bool
          inst_labels: [K] int64
        """
        H, W = inst_ids.shape
        inst_masks = []
        inst_labels = []

        unique_vals = np.unique(inst_ids)
        unique_vals = unique_vals[unique_vals >= 1000]  # Cityscapes 规范：<1000 是 void

        for inst_val in unique_vals:
            lid = int(inst_val // 1000)  # 高位是 labelId
            if lid not in self.LABELID_TO_FIVECLS:
                continue
            cls_id = self.LABELID_TO_FIVECLS[lid]
            if cls_id <= 0:
                continue
            mask = (inst_ids == inst_val)
            area = int(mask.sum())
            if area < min_area:
                continue
            inst_masks.append(mask)
            inst_labels.append(cls_id)

        if len(inst_masks) == 0:
            return np.zeros((0, H, W), dtype=bool), np.zeros((0,), dtype=np.int64)

        inst_masks_arr = np.stack(inst_masks, axis=0).astype(bool)
        inst_labels_arr = np.array(inst_labels, dtype=np.int64)
        return inst_masks_arr, inst_labels_arr

    def _maybe_color_aug(self, pil_img: PILImage) -> PILImage:
        if not self.use_color_aug:
            return pil_img
        # 你如果想加 ColorJitter、Gamma 等，可以在这里扩展
        return pil_img

    def __getitem__(self, idx: int):
        img_path, label_path = self.image_label_pairs[idx]
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        label_id = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        label_5 = self._encode_label_5cls(label_id)

        inst_path = self.instance_paths.get(img_path, None)
        if inst_path is not None:
            inst_ids = cv2.imread(inst_path, cv2.IMREAD_UNCHANGED)
        else:
            inst_ids = np.zeros_like(label_id, dtype=np.int32)

        if self.split == 'train':
            # ---- 1) scale jitter ----
            if self.use_scale_jitter:
                scale = random.uniform(self.scale_range[0], self.scale_range[1])
                image, label_5, inst_ids = _resize_all(image, label_5, inst_ids, scale)

            # ---- 2) rotate ----
            if self.use_rotate and (random.random() < self.rotate_prob):
                angle = random.uniform(-self.rotate_max_deg, self.rotate_max_deg)
                image = _rotate_image(image, angle)
                label_5 = _rotate_label(label_5, angle, border_value=255)
                inst_ids = _rotate_label(inst_ids, angle, border_value=0)

            # ---- 3) horizontal flip ----
            if self.use_hflip and (random.random() < self.hflip_prob):
                image = cv2.flip(image, 1)
                label_5 = cv2.flip(label_5, 1)
                inst_ids = cv2.flip(inst_ids, 1)

            # ---- 4) crop (random / target / boundary) + retry ----
            image_c, label_c, inst_c = image, label_5, inst_ids
            for attempt in range(self.max_retry + 1):
                mode = self._choose_crop_mode()
                if mode == 'random':
                    cy, cx = None, None
                elif mode == 'target':
                    dens = _target_density(label_5)
                    cy, cx = _density_center_sample(dens, self.crop_h, self.crop_w)
                else:
                    edges = _boundary_map(label_5, width=3)
                    cy, cx = _density_center_sample(edges, self.crop_h, self.crop_w)

                image_c, label_c, inst_c = _random_crop_all(
                    image, label_5, inst_ids,
                    self.crop_h, self.crop_w,
                    None if cy is None else (cy, cx)
                )

                # 小类像素占比检查
                small_pixels = np.isin(label_c, list(self.SMALL_CLASS_IDS)).sum()
                ratio = small_pixels / (label_c.size + 1e-8)
                satisfied = (ratio >= self.small_ratio_thresh)
                if (not self.use_retry) or satisfied or \
                   (random.random() > self.retry_prob) or \
                   (attempt == self.max_retry):
                    break

            # ---- 5) occlusion ----
            if self.use_occlusion and (random.random() < self.occlusion_prob):
                num_shapes = random.randint(self.occlusion_shapes[0], self.occlusion_shapes[1])
                image_c, label_c, inst_c = _apply_occlusion_all(
                    image_c, label_c, inst_c,
                    num_shapes=num_shapes,
                    size_range=self.occlusion_size
                )

            # ---- 6) build instance GT ----
            inst_masks_np, inst_labels_np = self._build_instances_from_instance_ids(label_c, inst_c)

            pil_img = PILImage.fromarray(image_c)
            pil_img = self._maybe_color_aug(pil_img)
            image_t = TF.to_tensor(pil_img)
            image_t = _normalize_img_tensor(image_t)
            label_t = torch.from_numpy(label_c.astype(np.int64))
            inst_masks_t = torch.from_numpy(inst_masks_np.astype(bool))
            inst_labels_t = torch.from_numpy(inst_labels_np.astype(np.int64))

            out = {
                'image': image_t,
                'label': label_t,
                'inst_masks': inst_masks_t,
                'inst_labels': inst_labels_t,
            }
            if self.return_meta:
                out['meta'] = {'img_path': img_path}
            return out

        # ---------- val / test: 不增强，整图 ---------- #
        inst_masks_np, inst_labels_np = self._build_instances_from_instance_ids(label_5, inst_ids)
        image_t = TF.to_tensor(PILImage.fromarray(image))
        image_t = _normalize_img_tensor(image_t)
        label_t = torch.from_numpy(label_5.astype(np.int64))
        inst_masks_t = torch.from_numpy(inst_masks_np.astype(bool))
        inst_labels_t = torch.from_numpy(inst_labels_np.astype(np.int64))
        out = {
            'image': image_t,
            'label': label_t,
            'inst_masks': inst_masks_t,
            'inst_labels': inst_labels_t,
        }
        if self.return_meta:
            out['meta'] = {'img_path': img_path}
        return out


# ---------------------- collate & class weight ---------------------- #

def instance_collate_fn(batch: List[Dict]):
    """
    专门给实例任务的 collate：
      - image, label: stack 成 tensor
      - inst_masks, inst_labels: 保持为 list，每个元素是 [Ki,...] 的 tensor
    """
    images = torch.stack([b['image'] for b in batch], dim=0)
    labels = torch.stack([b['label'] for b in batch], dim=0)
    inst_masks = [b['inst_masks'] for b in batch]
    inst_labels = [b['inst_labels'] for b in batch]

    out = {
        'image': images,
        'label': labels,
        'inst_masks': inst_masks,
        'inst_labels': inst_labels,
    }
    if 'meta' in batch[0]:
        out['meta'] = [b['meta'] for b in batch]
    return out


def compute_class_weights(dataloader: DataLoader, num_classes: int = 5) -> torch.Tensor:
    """
    只看语义 label，计算 5 类权重
    """
    print("正在计算 Cityscapes 类别权重（最多采样50个batch）...")
    class_counts = np.zeros(num_classes, dtype=np.float64)
    total_batches = min(50, len(dataloader))
    for i, batch in enumerate(dataloader):
        if i >= total_batches:
            break
        labels = batch['label'].numpy()
        for c in range(num_classes):
            class_counts[c] += (labels == c).sum()

    total_pixels = class_counts.sum()
    class_counts[class_counts == 0] = 1.0
    weights = total_pixels / class_counts
    weights = weights / weights.mean()
    for cid, w in enumerate(weights):
        print(f"  class {cid}: {w:.4f}")
    return torch.from_numpy(weights.astype(np.float32))


# ---------------------- 自测 ---------------------- #

if __name__ == '__main__':
    if os.path.exists(CITYSCAPES_ROOT):
        train_set = CityscapesDataset(
            root_dir=CITYSCAPES_ROOT,
            split='train',
            crop_size=(1024, 1024),
            use_scale_jitter=True,
            scale_range=(0.5, 2.0),
            use_hflip=True,
            hflip_prob=0.5,
            use_rotate=True,
            rotate_prob=0.3,
            rotate_max_deg=10.0,
            crop_mode_ratio=(0.7, 0.2, 0.1),
            small_ratio_thresh=0.005,
            use_retry=False,
            retry_prob=0.2,
            max_retry=5,
            use_occlusion=True,
            occlusion_prob=0.2,
            occlusion_shapes=(2, 5),
            occlusion_size=(32, 96),
        )
        loader = DataLoader(
            train_set,
            batch_size=6,
            shuffle=True,
            num_workers=8,
            pin_memory=True,
            drop_last=True,
            collate_fn=instance_collate_fn,
        )
        batch = next(iter(loader))
        print("Train image:", batch['image'].shape)       # [B,3,1024,1024]
        print("Train label:", batch['label'].shape)       # [B,1024,1024]
        print("inst_masks[0]:", batch['inst_masks'][0].shape)
        print("inst_labels[0]:", batch['inst_labels'][0].shape)
    else:
        print("Cityscapes root not found:", CITYSCAPES_ROOT)
