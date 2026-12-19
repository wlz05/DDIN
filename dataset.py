# -*- coding: utf-8 -*-
# DDIN: Domain-aware Disentangled Interaction Network for Multimodal Fake News Detection (accepted by WISE 2026)

import torch
import torch.utils.data as data
from PIL import Image
import ntpath
from pathlib import Path
import os
import pandas as pd
import torchvision.transforms as transforms
import logging
from utils.features import binary_labels

logger = logging.getLogger(__name__)

class dataset(data.Dataset):
    def __init__(
        self,
        root_path,
        bert_tokenizer_instance,
        clip_processor_instance,
        dataset_name="gossip",
        image_size=224,
        is_train=True,
        data_augment=False,
        duplicate_fake_times=0,
        bert_max_len=128,
        clip_max_len=77,
        category_dict=None
    ):
        self.bert_tokenizer = bert_tokenizer_instance
        self.clip_processor = clip_processor_instance
        if duplicate_fake_times != 0 or data_augment:
            raise ValueError("Each source annotation must be used once without data expansion")
        if self.bert_tokenizer is None or self.clip_processor is None:
            raise ValueError("Both text and image processors are required")
        if not isinstance(is_train, bool):
            raise ValueError("Expected a training or test role")
        if ntpath.isabs(str(root_path)) or ntpath.splitdrive(str(root_path))[0] or str(root_path).startswith("~/"):
            raise ValueError("Dataset root must be relative")
        self.dataset_name = dataset_name.lower()
        if self.dataset_name not in ("politi", "gossip"):
            raise ValueError("Expected politi or gossip")
        super().__init__()
        self.is_train = is_train
        self.root_path = root_path
        self.image_size = image_size
        self.bert_max_len = bert_max_len
        self.clip_max_len = clip_max_len

        self.label_dict = []

        dataset_folder_path = self.root_path
        if not os.path.isdir(dataset_folder_path):
             logger.error(f"Dataset root is not a valid directory: {self.root_path}")
             raise FileNotFoundError(f"Dataset root invalid: {self.root_path}")

        csv_file_name = f"{self.dataset_name}_{'train' if self.is_train else 'test'}.csv"
        csv_path = os.path.join(dataset_folder_path, csv_file_name)
        if not os.path.exists(csv_path):
            logger.error(f"CSV file not found in {dataset_folder_path}: {csv_file_name}")
            raise FileNotFoundError(f"CSV file not found in {dataset_folder_path}: {csv_file_name}")

        logger.info(f"Loading data from CSV: {csv_path}")
        try:
            data_df = pd.read_csv(csv_path, dtype={'image_id': str, 'image': str})
            potential_text_cols = ['content', 'text', 'post_text']
            fill_dict = {col: '' for col in potential_text_cols if col in data_df.columns}
            data_df.fillna(fill_dict, inplace=True)
        except Exception as e:
            logger.error(f"Failed to read CSV {csv_path}: {e}")
            raise

        content_col = None
        if 'post_text' in data_df.columns: content_col = 'post_text'
        elif 'content' in data_df.columns: content_col = 'content'
        elif 'text' in data_df.columns: content_col = 'text'
        else: raise ValueError(f"CSV {csv_path} missing text column.")
        logger.info(f"Using text column: '{content_col}'")

        image_id_col = None
        if 'image_id' in data_df.columns: image_id_col = 'image_id'
        elif 'image' in data_df.columns: image_id_col = 'image'
        else: raise ValueError(f"CSV {csv_path} missing image ID column.")
        logger.info(f"Using image ID column: '{image_id_col}'")

        label_col = 'label'
        if label_col not in data_df.columns: raise ValueError(f"CSV {csv_path} missing label column.")

        labels = binary_labels(data_df[label_col].to_numpy())
        if not len(labels):
            raise ValueError("Dataset is empty")
        self.pos_weight, self.thresh = None, None
        if self.is_train:
            real_news_num = int(labels.sum())
            fake_news_num = len(labels) - real_news_num
            self.pos_weight = torch.tensor(fake_news_num / real_news_num if real_news_num else 1.0)
            self.thresh = real_news_num / len(labels)

        image_folder_name = f"{self.dataset_name}_{'train' if self.is_train else 'test'}"
        image_base_dir = os.path.join(dataset_folder_path, image_folder_name)
        if not os.path.isdir(image_base_dir): raise FileNotFoundError(f"Expected image directory not found: {image_base_dir}")
        logger.info(f"Image base directory: {image_base_dir}")

        category_col = None
        if 'category' in data_df.columns:
            category_col = 'category'
        elif 'domain' in data_df.columns:
            category_col = 'domain'

        for index, (_, row) in enumerate(data_df.iterrows()):
            label = int(labels[index])
            image_id = str(row[image_id_col]).strip().replace('\\', '/')
            if (pd.isna(row[image_id_col]) or not image_id or image_id.startswith(('/', '~/'))
                    or ntpath.splitdrive(image_id)[0] or '..' in Path(image_id).parts):
                raise ValueError(f"Invalid relative image identifier at row {index + 1}")
            content = str(row[content_col])
            candidates = [Path(image_base_dir) / (image_id + ext) for ext in ('', '.jpg', '.png', '.jpeg')]
            full_image_path = next((path for path in candidates if path.is_file()), None)
            if full_image_path is None:
                raise FileNotFoundError(f"Missing source image at row {index + 1}")
            if category_col and category_dict:
                cat_str = str(row[category_col])
                category_val = category_dict.get(cat_str, 0)
            else:
                category_val = 0
            record = {"image_path": full_image_path, "label": label, "content": content, "category": category_val}
            self.label_dict.append(record)

        self.mae_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def __getitem__(self, index):
        record = self.label_dict[index]
        image_path = record["image_path"]
        content = record["content"]
        label = record["label"]
        category = record["category"]

        with Image.open(image_path) as source:
            img_pil = source.convert("RGB")
        img_mae = self.mae_transform(img_pil)
        clip_pixel_values = self.clip_processor(images=img_pil, return_tensors="pt")["pixel_values"].squeeze(0)
        bert = self.bert_tokenizer(content, padding="max_length", truncation=True,
                                   max_length=self.bert_max_len, return_tensors="pt")
        bert_input_ids = bert["input_ids"].squeeze(0)
        bert_attention_mask = bert["attention_mask"].squeeze(0)
        clip = self.clip_processor(text=content, return_tensors="pt", padding="max_length",
                                   truncation=True, max_length=self.clip_max_len)
        clip_input_ids = clip["input_ids"].squeeze(0)
        clip_attention_mask = clip["attention_mask"].squeeze(0)

        item = {'content': bert_input_ids,'content_masks': bert_attention_mask,'image': img_mae,'clip_image': clip_pixel_values,'clip_text': clip_input_ids,'clip_attention_mask': clip_attention_mask,'label': torch.tensor(label, dtype=torch.float),'category': torch.tensor(category, dtype=torch.long)}
        return item

    def __len__(self):
        return len(self.label_dict)

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
