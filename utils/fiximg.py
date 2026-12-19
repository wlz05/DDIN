# -*- coding: utf-8 -*-
# DDIN: Domain-aware Disentangled Interaction Network for Multimodal Fake News Detection (accepted by WISE 2026)

import pandas as pd
import torch
import ntpath
import os
from pathlib import Path
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

if __package__:
    from .features import save_features
else:
    from features import save_features

root = './FineFake/'

data_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def process_split(split):
    if split not in ("train", "val", "test"):
        raise ValueError("Unknown input split")
    pkl_path = root + f'{split}.pkl'
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"[ERROR] Data pickle not found: {pkl_path}")

    df = pd.read_pickle(pkl_path)
    images = []
    for number, value in enumerate(tqdm(df["image_path"]), 1):
        name = value.strip().replace('\\', '/') if isinstance(value, str) else ''
        if not name or name.startswith(('/', '~/')) or ntpath.splitdrive(name)[0] or '..' in Path(name).parts:
            raise ValueError(f"Invalid image path for {split} row {number}")
        with Image.open(Path(root) / name) as source:
            images.append(data_transforms(source.convert("RGB")))
    if not images:
        raise ValueError("Image preprocessing requires source images")
    output_path = Path(root) / f"f_{split}_loader.pkl"
    save_features(output_path, torch.stack(images), pkl_path, view="mae")

if __name__ == '__main__':
    for split_name in ['train', 'val', 'test']:
        process_split(split_name)

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
