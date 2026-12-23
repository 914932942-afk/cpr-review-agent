# -*- coding: utf-8 -*-
"""CPR-Coach 数据集：RGB 帧 + 多标签 + 区域掩码。
v2：支持可选的跨帧一致数据增强。默认关闭（可在构造时启用）。
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import cfg


def _frame_dir_of(clip_path: str, suffix: str = "") -> str:
    """clip path -> RGB 帧目录（在首个路径段后插入 suffix）。"""
    parts = clip_path.split("/")
    parts[0] = parts[0] + suffix
    return "/".join(parts)


def resolve_frame_dir(root: Path, clip_path: str, suffix: str) -> Path:
    """优先用带后缀的目录（CPR_Dataset_S0_BIG），不存在则退回原路径（Sup* 数据集）。"""
    if suffix:
        cand = root / _frame_dir_of(clip_path, suffix)
        if cand.is_dir():
            return cand
    return root / _frame_dir_of(clip_path, "")


def _list_frames(frame_dir: Path):
    """返回排序后的帧文件路径列表。"""
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    files = []
    for e in exts:
        files += list(frame_dir.glob(e))
    files = sorted(files, key=lambda p: p.name)
    return files


def _uniform_indices(total: int, t: int):
    """在 [0, total) 内均匀取 t 个帧索引。"""
    if total <= t:
        return list(range(total))
    return [int(round(i * (total - 1) / (t - 1))) for i in range(t)]


def _apply_video_augment(frames, img_size=224,
                         scale=(0.7, 1.0), flip_prob=0.5,
                         brightness=0.2, contrast=0.2, saturation=0.2):
    """对 (T, 3, H, W) 像素张量应用跨帧一致增强。"""
    T, C, H, W = frames.shape
    crop_area = random.uniform(*scale) * H * W
    aspect = random.uniform(3.0 / 4, 4.0 / 3)
    cw = min(int(round(np.sqrt(crop_area * aspect))), W)
    ch = min(int(round(np.sqrt(crop_area / aspect))), H)
    top = random.randint(0, max(H - ch, 0))
    left = random.randint(0, max(W - cw, 0))
    flip = random.random() < flip_prob
    bf = random.uniform(max(0, 1 - brightness), 1 + brightness)
    cf = random.uniform(max(0, 1 - contrast), 1 + contrast)
    sf = random.uniform(max(0, 1 - saturation), 1 + saturation)
    cj_ops = random.sample(["brightness", "contrast", "saturation"],
                            k=random.randint(0, 2))
    out = torch.zeros(T, C, img_size, img_size, dtype=frames.dtype)
    for t in range(T):
        f = frames[t]
        f = TF.resized_crop(f, top, left, ch, cw, (img_size, img_size))
        if flip: f = TF.hflip(f)
        for op in cj_ops:
            if op == "brightness": f = TF.adjust_brightness(f, bf)
            elif op == "contrast": f = TF.adjust_contrast(f, cf)
            elif op == "saturation": f = TF.adjust_saturation(f, sf)
        out[t] = f
    return out


class CPRDataset(Dataset):
    def __init__(self, split: str, cfg_mod=cfg, augment: bool = False):
        # 只存标量/字符串（不存 cfg 模块），保证 Dataset 可 pickle -> 支持 num_workers>0
        self._img_size = cfg_mod.IMG_SIZE
        self._processed = cfg_mod.PROCESSED
        self._data_root = cfg_mod.DATA_ROOT
        self._frame_dir_suffix = cfg_mod.FRAME_DIR_SUFFIX
        self._T = cfg_mod.T
        self.split = split
        self._augment = augment and (split == "train")
        self.transform = transforms.Compose([
            transforms.Resize((self._img_size, self._img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        clips = json.load(open(Path(self._processed) / "clips.json", encoding="utf-8"))["clips"]
        kp_index = json.load(open(Path(self._processed) / "kp_index.json", encoding="utf-8"))
        self.regions = kp_index["regions"]
        self.kp_clips = kp_index["clips"]

        self.items = [c for c in clips if c["split"] == split]
        root = Path(self._data_root)
        self.items = [c for c in self.items
                      if resolve_frame_dir(root, c["path"], self._frame_dir_suffix).is_dir()]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        path = item["path"]
        frames = item["frames"]
        labels = torch.tensor(item["labels"], dtype=torch.float32)
        indices = _uniform_indices(frames, self._T)

        frame_dir = resolve_frame_dir(Path(self._data_root), path, self._frame_dir_suffix)
        all_frames = _list_frames(frame_dir)
        if not all_frames:
            raise FileNotFoundError(f"未找到帧图像: {frame_dir}")

        if self._augment:
            # 增强路径：先放大，再随机裁剪/翻转/颜色抖动，再 Normalize
            img_t = transforms.Compose([transforms.ToTensor()])
            norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
            big = transforms.Resize((self._img_size * 2, self._img_size * 2))
            pil_frames = [Image.open(all_frames[min(i, len(all_frames) - 1)]).convert("RGB")
                          for i in indices]
            pil_frames = [big(f) for f in pil_frames]
            frames_t = torch.stack([img_t(f) for f in pil_frames])
            frames_t = _apply_video_augment(frames_t, img_size=self._img_size)
            T, C, H, W = frames_t.shape
            frames_t = norm(frames_t.reshape(-1, C, H, W)).reshape(T, C, H, W)
        else:
            imgs = []
            for i in indices:
                p = all_frames[min(i, len(all_frames) - 1)]
                imgs.append(self.transform(Image.open(p).convert("RGB")))
            frames_t = torch.stack(imgs)

        kp = self.kp_clips.get(path)
        masks = []
        if kp is not None:
            d = np.load(Path(self._processed) / kp["npz"])
            for rname in self.regions:
                m = d[rname][indices]
                masks.append(torch.from_numpy(np.asarray(m, dtype=np.float32)))
            mask_tensor = torch.stack(masks)
        else:
            mask_tensor = torch.zeros(
                (len(self.regions), self._T, 14, 14), dtype=torch.float32)

        return frames_t, mask_tensor, labels
