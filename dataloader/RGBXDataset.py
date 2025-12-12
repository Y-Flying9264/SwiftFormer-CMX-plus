import os

import cv2
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image


class RGBXDataset(data.Dataset):
    def __init__(self, setting, split_name, preprocess=None, file_length=None):
        super(RGBXDataset, self).__init__()
        self._split_name = split_name

        self._rgb_path = setting["rgb_root"]
        self._rgb_format = setting["rgb_format"]

        self._gt_path = setting["gt_root"]
        self._gt_format = setting["gt_format"]
        self._transform_gt = setting["transform_gt"]

        self._x_path = setting["x_root"]
        self._x_format = setting["x_format"]
        self._x_single_channel = setting["x_single_channel"]

        self._train_source = setting["train_source"]
        self._eval_source = setting["eval_source"]

        self.class_names = setting["class_names"]

        self._file_names = self._get_file_names(split_name)
        self._file_length = file_length
        self.preprocess = preprocess

    def __len__(self):
        if self._file_length is not None:
            return self._file_length
        return len(self._file_names)

    def __getitem__(self, index):
        if self._file_length is not None:
            item_name = self._construct_new_file_names(self._file_length)[index]
        else:
            item_name = self._file_names[index]

        rgb_path = os.path.join(self._rgb_path, item_name + self._rgb_format)
        x_path = os.path.join(self._x_path, item_name + self._x_format)
        gt_path = os.path.join(self._gt_path, item_name + self._gt_format)

        rgb = self._open_image(rgb_path, cv2.COLOR_BGR2RGB)

        # Read the label as an indexed image (mode='P') to preserve class indices.
        gt_img = Image.open(gt_path)
        gt = np.array(gt_img, dtype=np.uint8)

        if self._transform_gt:
            gt = self._gt_transform(gt)

        # Clamp labels into {0..num_classes-1, 255}.
        gt = self._sanitize_label_post(gt)

        if self._x_single_channel:
            x = self._open_image(x_path, cv2.IMREAD_GRAYSCALE)
            x = cv2.merge([x, x, x])
        else:
            x = self._open_image(x_path, cv2.COLOR_BGR2RGB)

        if self.preprocess is not None:
            rgb, gt, x = self.preprocess(rgb, gt, x)
            gt = self._sanitize_label_post(gt)

        if self._split_name == "train":
            rgb = torch.from_numpy(np.ascontiguousarray(rgb)).float()
            gt = torch.from_numpy(np.ascontiguousarray(gt)).long()
            x = torch.from_numpy(np.ascontiguousarray(x)).float()

        output_dict = dict(
            data=rgb,
            label=gt,
            modal_x=x,
            fn=str(item_name),
            n=len(self._file_names),
        )
        return output_dict

    def _get_file_names(self, split_name):
        assert split_name in ["train", "val"]
        source = self._train_source
        if split_name == "val":
            source = self._eval_source

        file_names = []
        with open(source) as f:
            files = f.readlines()

        for item in files:
            file_name = item.strip()
            file_names.append(file_name)

        return file_names

    def _construct_new_file_names(self, length):
        assert isinstance(length, int)
        files_len = len(self._file_names)
        new_file_names = self._file_names * (length // files_len)

        rand_indices = torch.randperm(files_len).tolist()
        new_indices = rand_indices[: length % files_len]

        new_file_names += [self._file_names[i] for i in new_indices]
        return new_file_names

    def get_length(self):
        return self.__len__()

    @staticmethod
    def _open_image(filepath, mode=cv2.IMREAD_COLOR, dtype=None):
        img = np.array(cv2.imread(filepath, mode), dtype=dtype)
        return img

    @staticmethod
    def _gt_transform(gt):
        """
        NYU-Depth v2 (40 classes):
          - Original: 0 = unlabeled, 1..40 = classes
          - Target:   0..39 = classes, 255 = ignore
        """
        gt = gt.astype(np.int32)

        new_gt = np.full_like(gt, 255, dtype=np.int32)

        valid_mask = (gt >= 1) & (gt <= 40)
        new_gt[valid_mask] = gt[valid_mask] - 1

        return new_gt.astype(np.uint8)

    def _sanitize_label_post(self, gt):
        """Restrict labels to {0..num_classes-1, 255}; set everything else to 255."""
        gt = gt.astype(np.int64)
        num_classes = len(self.class_names)
        invalid = (gt < 0) | ((gt != 255) & (gt >= num_classes))
        if np.any(invalid):
            gt[invalid] = 255
        return gt

    @classmethod
    def get_class_colors(*args):
        def uint82bin(n, count=8):
            """Return the binary representation of integer n (count = number of bits)."""
            return "".join([str((n >> y) & 1) for y in range(count - 1, -1, -1)])

        N = 41
        cmap = np.zeros((N, 3), dtype=np.uint8)
        for i in range(N):
            r, g, b = 0, 0, 0
            idx = i
            for j in range(7):
                str_id = uint82bin(idx)
                r = r ^ (np.uint8(str_id[-1]) << (7 - j))
                g = g ^ (np.uint8(str_id[-2]) << (7 - j))
                b = b ^ (np.uint8(str_id[-3]) << (7 - j))
                idx = idx >> 3
            cmap[i, 0] = r
            cmap[i, 1] = g
            cmap[i, 2] = b

        class_colors = cmap.tolist()
        return class_colors
