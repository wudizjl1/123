"""
use_scale_jitter, scale_range
crop_size, crop_mode_ratio, small_ratio_thresh, use_retry, retry_prob, max_retry
use_hflip, hflip_prob; use_rotate, rotate_prob, rotate_max_deg
use_copy_paste, copy_paste_prob, paste_inst_per_img, paste_scale_range
use_occlusion, occlusion_prob, occlusion_shapes, occlusion_size
use_color_aug（默认 False）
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
from torch.utils.data.dataloader import default_collate

def _normalize_img_tensor(img: torch.Tensor) -> torch.Tensor:
    # ImageNet/SAM2 风格归一化
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    return TF.normalize(img, mean=mean, std=std)


def _resize_keep_ratio(image: np.ndarray, label: np.ndarray, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    label = cv2.resize(label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return image, label


def _rotate(image: np.ndarray, label: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle_deg, 1.0)
    image_r = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    label_r = cv2.warpAffine(label, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return image_r, label_r


def _pad_to_min_size(image: np.ndarray, label: np.ndarray, min_h: int, min_w: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    if pad_h == 0 and pad_w == 0:
        return image, label
    # 图像镜像填充；标签255填充
    image_p = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    label_p = cv2.copyMakeBorder(label, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255)
    return image_p, label_p


def _random_crop(image: np.ndarray, label: np.ndarray, crop_h: int, crop_w: int, yx: Optional[Tuple[int,int]]=None) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    if h < crop_h or w < crop_w:
        image, label = _pad_to_min_size(image, label, crop_h, crop_w)
        h, w = image.shape[:2]
    if yx is None:
        y = random.randint(0, h - crop_h)
        x = random.randint(0, w - crop_w)
    else:
        y, x = yx
        y = max(0, min(y, h - crop_h))
        x = max(0, min(x, w - crop_w))
    return image[y:y+crop_h, x:x+crop_w], label[y:y+crop_h, x:x+crop_w]


def _boundary_map(label: np.ndarray, width: int=3) -> np.ndarray:
    hdiff = (label != np.roll(label, 1, axis=0))
    wdiff = (label != np.roll(label, 1, axis=1))
    edges = (hdiff | wdiff).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, width))
    edges = cv2.dilate(edges, kernel, iterations=1)
    return edges


def _density_center_sample(dens, crop_h, crop_w, rng=None):
    """
    从密度图 dens 采样裁剪中心，保证:
      - 概率非负、无 NaN/Inf
      - 在可放置裁剪窗口的有效区域内
      - 若密度全零/非法，回退为均匀分布或图像中心
    """
    import numpy as np

    H, W = dens.shape
    ph, pw = crop_h // 2, crop_w // 2

    prob = np.asarray(dens, dtype=np.float32)
    # 清理异常值并截断为非负
    prob = np.nan_to_num(prob, nan=0.0, posinf=0.0, neginf=0.0)
    prob[prob < 0] = 0.0

    # 边界（放不下裁剪窗口的中心）置零
    if ph > 0:
        prob[:ph, :] = 0.0
        prob[-ph:, :] = 0.0
    if pw > 0:
        prob[:, :pw] = 0.0
        prob[:, -pw:] = 0.0

    s = float(prob.sum())
    if not np.isfinite(s) or s <= 0.0:
        # 回退到有效区域上的均匀分布
        prob.fill(0.0)
        if (H - 2 * ph) > 0 and (W - 2 * pw) > 0:
            prob[ph:H - ph, pw:W - pw] = 1.0
        s = float(prob.sum())

    if not np.isfinite(s) or s <= 0.0:
        # 仍无解则直接取图像中心
        return int(H // 2), int(W // 2)

    probs = (prob / s).reshape(-1)
    # 保险：再次裁剪并二次归一
    probs = np.clip(probs, 0.0, None)
    ps = float(probs.sum())
    if not np.isfinite(ps) or ps <= 0.0:
        return int(H // 2), int(W // 2)
    probs /= ps

    # 采样
    idx = np.random.choice(probs.size, p=probs)
    cy, cx = np.unravel_index(idx, (H, W))
    return int(cy), int(cx)


def _apply_occlusion(image: np.ndarray, label: np.ndarray, num_shapes: int=3, size_range: Tuple[int,int]=(32, 96)) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    for _ in range(num_shapes):
        sh = random.randint(size_range[0], size_range[1])
        sw = random.randint(size_range[0], size_range[1])
        y = random.randint(0, max(0, h - sh))
        x = random.randint(0, max(0, w - sw))
        image[y:y+sh, x:x+sw] = 0  # 遮挡像素
        label[y:y+sh, x:x+sw] = 255  # ignore
    return image, label


class CityscapesDataset(Dataset):
    """
    Cityscapes数据集加载器（可开关、参数化）
    训练默认策略：
      - 等比缩放(0.5–2.0) + 裁剪 1024×1024：随机 / 目标感知 / 边界感知（重试保证小类像素阈值）
      - 水平翻转 p=0.5、旋转 ±10° p=0.3（标签最近邻）
      - Copy-Paste（使用 instanceIds）
      - 可选遮挡（标签置 255）
      - 无颜色/成像增强（可开关，默认关闭）
    验证/测试：
      - 不增强，返回整图（1024×2048）
    """


    CLASSES = [
        'background',  # 0
        'big_vehicle',  # 1
        'small_vehicle',  # 2
        'non_motor',  # 3
        'pedestrian',  # 4
    ]


    ID_TO_TRAINID = {
        # 背景相关，统一并入 background(0)
        7: 0,  # road
        8: 0,  # sidewalk
        11: 0,  # building
        12: 0,  # wall
        13: 0,  # fence
        17: 0,  # pole
        19: 0,  # traffic light
        20: 0,  # traffic sign
        21: 0,  # vegetation
        22: 0,  # terrain
        23: 0,  # sky

        # 行人相关 -> pedestrian(4)
        24: 4,  # person
        25: 4,  # rider

        # 小车 -> small_vehicle(2)
        26: 2,  # car

        # 大车 -> big_vehicle(1)
        27: 1,  # truck
        28: 1,  # bus
        31: 1,  # train

        # 非机动车 -> non_motor(3)
        32: 3,  # motorcycle
        33: 3,  # bicycle
    }


    # 小类集合（trainId）
    SMALL_CLASS_TRAINIDS = {3, 4} #non_motor / pedestrian

    def __init__(
        self,
        root_dir: str,
        split: str='train',
        # 尺寸与几何
        crop_size: Tuple[int,int]=(1024, 1024),
        use_scale_jitter: bool=True,
        scale_range: Tuple[float,float]=(0.5, 2.0),
        use_hflip: bool=True,
        hflip_prob: float=0.5,
        use_rotate: bool=True,
        rotate_prob: float=0.3,
        rotate_max_deg: float=10.0,
        # 裁剪采样模式
        crop_mode_ratio: Tuple[float,float,float]=(0.5, 0.3, 0.2),  # random / target-aware / edge-aware
        small_ratio_thresh: float=0.005,  # 小类像素占比阈值 0.5%
        use_retry: bool=False,
        retry_prob: float=0.5,
        max_retry: int=10,
        # 小目标专项增强
        use_copy_paste: bool=False,
        copy_paste_prob: float=0.35,
        paste_inst_per_img: Tuple[int,int]=(3, 8),
        paste_scale_range: Tuple[float,float]=(0.7, 1.3),
        # 遮挡
        use_occlusion: bool=True,
        occlusion_prob: float=0.2,
        occlusion_shapes: Tuple[int,int]=(2,5),
        occlusion_size: Tuple[int,int]=(32,96),
        # 颜色/成像增强（默认禁用）
        use_color_aug: bool=False,
        # 其它
        return_meta: bool=False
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

        self.use_copy_paste = use_copy_paste and (split == 'train')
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

        self.image_label_pairs: List[Tuple[str,str]] = []
        self.instance_paths: Dict[str, str] = {}
        self._collect_files()

        # id 映射表
        self.id_map = self._create_id_mapping()

        mode_str = "训练" if split=='train' else split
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
                inst_name  = img_name.replace('_leftImg8bit.png', '_gtFine_instanceIds.png')
                inst_path  = os.path.join(city_label_dir, inst_name)
                if not os.path.exists(label_path):
                    print(f"警告: 缺少标签 {label_path}")
                    continue
                self.image_label_pairs.append((img_path, label_path))
                if os.path.exists(inst_path):
                    self.instance_paths[img_path] = inst_path

    def _create_id_mapping(self):
        id_map = np.ones(256, dtype=np.uint8) * 255
        for label_id, train_id in self.ID_TO_TRAINID.items():
            id_map[label_id] = train_id
        return id_map

    def _encode_label(self, label_id_img: np.ndarray) -> np.ndarray:
        return self.id_map[label_id_img]

    def __len__(self):
        # 按图计数（每次 __getitem__ 产生 1 个 patch 或整图）
        return len(self.image_label_pairs)

    def _choose_crop_mode(self) -> str:
        r = random.random()
        if r < self.crop_mode_ratio[0]:
            return 'random'
        elif r < self.crop_mode_ratio[0] + self.crop_mode_ratio[1]:
            return 'target'
        else:
            return 'edge'

    def _target_density(self, label_trainId: np.ndarray) -> np.ndarray:
        mask = np.isin(label_trainId, list(self.SMALL_CLASS_TRAINIDS)).astype(np.uint8)
        return mask

    def _build_instances_from_semantic(
        self,
        label_train: np.ndarray,
        fg_ids: Optional[List[int]] = None,
        min_area: int = 32
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        根据 5 类语义标签构造实例 GT（伪实例）:
          - 只对前景类做连通域: 默认 [1,2,3,4] = big/small/non-motor/ped
          - 每个连通域 = 一个实例
          - 面积小于 min_area 的实例丢弃
        返回:
          inst_masks: [K, H, W] bool
          inst_labels: [K] int64, 每个值是类别ID（1~4）
        """
        if fg_ids is None:
            # 当前 5 类配置: 0=背景, 1=大车, 2=小车, 3=非机动车, 4=行人
            fg_ids = [1, 2, 3, 4]

        H, W = label_train.shape
        inst_masks: List[np.ndarray] = []
        inst_labels: List[int] = []

        for cls_id in fg_ids:
            fg = (label_train == cls_id).astype(np.uint8)
            if fg.sum() == 0:
                continue

            # 连通域分割
            num_cc, comp = cv2.connectedComponents(fg, connectivity=8)
            for k in range(1, num_cc):  # 0 是背景
                mask_k = (comp == k)
                area = int(mask_k.sum())
                if area < min_area:
                    continue
                inst_masks.append(mask_k)
                inst_labels.append(cls_id)

        if len(inst_masks) == 0:
            inst_masks_arr = np.zeros((0, H, W), dtype=bool)
            inst_labels_arr = np.zeros((0,), dtype=np.int64)
        else:
            inst_masks_arr = np.stack(inst_masks, axis=0).astype(bool)  # [K,H,W]
            inst_labels_arr = np.array(inst_labels, dtype=np.int64)     # [K]

        return inst_masks_arr, inst_labels_arr


    def _copy_paste(self, img: np.ndarray, lab_trainId: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if (not self.use_copy_paste) or (random.random() > self.copy_paste_prob) or (len(self.instance_paths) == 0):
            return img, lab_trainId

        donor_idx = random.randint(0, len(self.image_label_pairs)-1)
        donor_img_path, donor_lab_path = self.image_label_pairs[donor_idx]
        if donor_img_path not in self.instance_paths:
            return img, lab_trainId
        donor_inst_path = self.instance_paths[donor_img_path]

        donor_img = cv2.cvtColor(cv2.imread(donor_img_path), cv2.COLOR_BGR2RGB)
        donor_lab_id = cv2.imread(donor_lab_path, cv2.IMREAD_GRAYSCALE)
        donor_lab_train = self._encode_label(donor_lab_id)
        donor_inst = cv2.imread(donor_inst_path, cv2.IMREAD_UNCHANGED)  # 16-bit instance ids

        unique_vals = np.unique(donor_inst)
        unique_vals = unique_vals[unique_vals >= 1000]  # 过滤非实例
        Ht, Wt = img.shape[:2]
        pasted = 0
        num_to_paste = random.randint(self.paste_inst_per_img[0], self.paste_inst_per_img[1])
        tries = 0
        while pasted < num_to_paste and tries < num_to_paste * 6:
            tries += 1
            inst_val = int(np.random.choice(unique_vals))
            cid = inst_val // 1000  # labelId
            if cid not in self.ID_TO_TRAINID:
                continue
            tid = self.ID_TO_TRAINID[cid]
            if tid not in self.SMALL_CLASS_TRAINIDS:
                continue
            mask = (donor_inst == inst_val).astype(np.uint8)
            ys, xs = np.where(mask > 0)
            if ys.size == 0:
                continue
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            area = (y1 - y0 + 1) * (x1 - x0 + 1)
            if area > 0.01 * donor_img.shape[0] * donor_img.shape[1]:  # >1% 全图面积则跳过
                continue

            inst_img = donor_img[y0:y1+1, x0:x1+1]
            inst_lab = donor_lab_train[y0:y1+1, x0:x1+1]
            inst_msk = mask[y0:y1+1, x0:x1+1]

            scale = random.uniform(self.paste_scale_range[0], self.paste_scale_range[1])
            new_h = max(1, int(inst_img.shape[0] * scale))
            new_w = max(1, int(inst_img.shape[1] * scale))
            inst_img_r = cv2.resize(inst_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            inst_msk_r = cv2.resize(inst_msk, (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(bool)
            inst_lab_r = cv2.resize(inst_lab, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            if new_h >= Ht or new_w >= Wt:
                continue
            oy = random.randint(0, Ht - new_h)
            ox = random.randint(0, Wt - new_w)
            roi = (slice(oy, oy+new_h), slice(ox, ox+new_w))

            if inst_msk_r.sum() == 0:
                continue
            img[roi][inst_msk_r] = inst_img_r[inst_msk_r]
            lab_trainId[roi][inst_msk_r] = inst_lab_r[inst_msk_r]
            pasted += 1

        return img, lab_trainId

    def _maybe_color_aug(self, pil_img: PILImage) -> PILImage:
        # 保持参数化接口，默认禁用
        if not self.use_color_aug:
            return pil_img
        # 可按需扩展颜色增强（示例占位）
        return pil_img

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, label_path = self.image_label_pairs[idx]
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        label_id = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        label_train = self._encode_label(label_id)

        if self.split == 'train':
            # 等比缩放
            if self.use_scale_jitter:
                scale = random.uniform(self.scale_range[0], self.scale_range[1])
                image, label_train = _resize_keep_ratio(image, label_train, scale)

            # 旋转
            if self.use_rotate and (random.random() < self.rotate_prob):
                angle = random.uniform(-self.rotate_max_deg, self.rotate_max_deg)
                image, label_train = _rotate(image, label_train, angle)

            # 水平翻转
            if self.use_hflip and (random.random() < self.hflip_prob):
                image = cv2.flip(image, 1)
                label_train = cv2.flip(label_train, 1)

            # 裁剪（随机/目标感知/边界感知）+ 重试
            for attempt in range(self.max_retry + 1):
                mode = self._choose_crop_mode()
                if mode == 'random':
                    crop_yx = None
                elif mode == 'target':
                    dens = self._target_density(label_train)
                    cy, cx = _density_center_sample(dens, self.crop_h, self.crop_w)
                    crop_yx = (cy, cx)
                else:
                    edges = _boundary_map(label_train, width=3)
                    cy, cx = _density_center_sample(edges, self.crop_h, self.crop_w)
                    crop_yx = (cy, cx)

                imc, lbc = _random_crop(image, label_train, self.crop_h, self.crop_w, crop_yx)

                # 小类像素占比检查
                small_pixels = np.isin(lbc, list(self.SMALL_CLASS_TRAINIDS)).sum()
                ratio = small_pixels / (lbc.size + 1e-8)
                satisfied = (ratio >= self.small_ratio_thresh)
                if (not self.use_retry) or satisfied or (random.random() > self.retry_prob) or (attempt == self.max_retry):
                    image_c, label_c = imc, lbc
                    break

            # Copy-Paste
            image_c, label_c = self._copy_paste(image_c, label_c)

            # 遮挡（标签置 255）
            if self.use_occlusion and (random.random() < self.occlusion_prob):
                num_shapes = random.randint(self.occlusion_shapes[0], self.occlusion_shapes[1])
                image_c, label_c = _apply_occlusion(image_c, label_c, num_shapes=num_shapes, size_range=self.occlusion_size)

            #构造实例GT
            inst_masks_np, inst_labels_np = self._build_instances_from_semantic(label_c)
            inst_masks_t = torch.from_numpy(inst_masks_np.astype(bool))  # [K,H,W]
            inst_labels_t = torch.from_numpy(inst_labels_np.astype(np.int64))  # [K]


            # 转 tensor + 归一化
            pil_img = PILImage.fromarray(image_c)
            pil_img = self._maybe_color_aug(pil_img)
            image_t = TF.to_tensor(pil_img)
            image_t = _normalize_img_tensor(image_t)
            label_t = torch.from_numpy(label_c.astype(np.int64))



            out = {'image': image_t,
                   'label': label_t,
                   'inst_masks': inst_masks_t,
                   'inst_labels': inst_labels_t,
            }
            if self.return_meta:
                out['meta'] = {'img_path': img_path}

            return out

        else:
            # 验证/测试：不增强，返回整图
            inst_masks_np, inst_labels_np = self._build_instances_from_semantic(label_train)
            inst_masks_t = torch.from_numpy(inst_masks_np.astype(bool))
            inst_labels_t = torch.from_numpy(inst_labels_np.astype(np.int64))


            image_t = TF.to_tensor(PILImage.fromarray(image))
            image_t = _normalize_img_tensor(image_t)
            label_t = torch.from_numpy(label_train.astype(np.int64))
            out = {'image': image_t,
                   'label': label_t,
                   'inst_masks': inst_masks_t,
                   'inst_labels': inst_labels_t,
            }
            if self.return_meta:
                out['meta'] = {'img_path': img_path}
            return out


def cityscapes_collate_fn(batch):
    """
    自定义 collate:
      - image, label: 堆叠成 [B,...] tensor
      - inst_masks, inst_labels: 保持 list[Tensor]，每个元素对应一张图的 K_i 个实例
      - meta: 保持 list[dict]
    """
    images = [b['image'] for b in batch]
    labels = [b['label'] for b in batch]

    batch_out = {
        'image': torch.stack(images, dim=0),   # [B,3,H,W]
        'label': torch.stack(labels, dim=0),   # [B,H,W]
    }

    # 实例相关：list 形式
    if 'inst_masks' in batch[0]:
        batch_out['inst_masks'] = [b['inst_masks'] for b in batch]   # list, len=B, 每个 [K_i,H,W]
    if 'inst_labels' in batch[0]:
        batch_out['inst_labels'] = [b['inst_labels'] for b in batch] # list, len=B, 每个 [K_i]

    # meta 信息（如果有）
    if 'meta' in batch[0]:
        batch_out['meta'] = [b['meta'] for b in batch]               # list[dict]

    return batch_out


def compute_class_weights(dataloader: DataLoader, num_classes: int=5) -> torch.Tensor:
    """
    计算类别权重（用于处理类别不平衡）
    """

    class_counts = np.zeros(num_classes, dtype=np.float64)
    total_batches = min(50, len(dataloader))
    for i, batch in enumerate(dataloader):
        if i >= total_batches:
            break
        labels = batch['label'].numpy()
        for c in range(num_classes):
            class_counts[c] += np.sum(labels == c)

    total = class_counts.sum() + 1e-8
    class_weights = total / (num_classes * (class_counts + 1e-10))
    class_weights = class_weights / class_weights.sum() * num_classes
    for i, w in enumerate(class_weights):
        cname = CityscapesDataset.CLASSES[i] if i < len(CityscapesDataset.CLASSES) else f"class_{i}"
        print(f"  {cname}: {w:.4f}")
    return torch.FloatTensor(class_weights)


# 最小自测
if __name__ == "__main__":

    CITYSCAPES_ROOT = r"G:\SAM\sam2-main\data\cityscapes"

    if os.path.exists(CITYSCAPES_ROOT):
        print("=== 测试 Cityscapes 训练集（patch）===")
        train_set = CityscapesDataset(
            root_dir=CITYSCAPES_ROOT,
            split='train',
            crop_size=(1024,1024),

            use_scale_jitter=True, scale_range=(0.5, 2.0),
            use_hflip=True, hflip_prob=0.3,
            use_rotate=True, rotate_prob=0.3, rotate_max_deg=10.0,
            crop_mode_ratio=(0.7, 0.2, 0.1),
            small_ratio_thresh=0.005, use_retry=False, retry_prob=0.2, max_retry=5,
            use_copy_paste=False, copy_paste_prob=0.15, paste_inst_per_img=(2,5), paste_scale_range=(0.7,1.3),
            use_occlusion=True
        )
        train_loader = DataLoader(train_set, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        batch = next(iter(train_loader))
        print("Train batch image:", batch['image'].shape)  # [B, 3, 1024, 1024]
        print("Train batch label:", batch['label'].shape)  # [B, 1024, 1024]
        print("Label unique (sample):", torch.unique(batch['label'][0])[:10])

        print("\n=== 测试 Cityscapes 验证集（整图）===")
        val_set = CityscapesDataset(root_dir=CITYSCAPES_ROOT, split='val', return_meta=True)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=1)
        vb = next(iter(val_loader))
        print("Val batch image:", vb['image'].shape)    # [1, 3, 1024, 2048]
        print("Val batch label:", vb['label'].shape)    # [1, 1024, 2048]
    else:
        print("跳过 Cityscapes 测试：未找到路径", CITYSCAPES_ROOT)