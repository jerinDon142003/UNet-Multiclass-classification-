# Role on dataset
# - Load your image
# - Load the matching mask
# - Convert them to Tensors
# - Return them in a format the model understands

# Read filenames, join folder paths and Navigate directories.
import os
import cv2

import torch

# we must inherit from Dataset so that PyTorch can work with our custom dataset.
from torch.utils.data import Dataset
import numpy as np


class SegamentationDataset(Dataset):
    # Points to the image_dirctory and the masks_directory.
    # why augment because we are using data augmentation during training not in validation or testing phase
    def __init__(self, image_dir, mask_dir, augment=True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        # os.listdir() loads all file names only file name not file path from a directory and stores them inside your class for later use.
        self.images = sorted(os.listdir(image_dir))
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # Every time DataLoader asks for a batch, this function is called.
        # This create something like image_path= "data/images/1.png"
        # os.path.join() is used because it automatically uses correct slashes, works both on windows, linus and even mac.

        image_name = self.images[index]

        img_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, image_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, 0)

        # Data Augmentation

        crop_size = 352
        h, w = image.shape[:2]
        if self.augment:
            left = np.random.randint(0, w - crop_size)
        else:
            left = (w - crop_size) // 2
        image = image[:, left : left + crop_size]
        mask = mask[:, left : left + crop_size]

        # Self.augment == True when training.
        if self.augment:
            # Image Horizontal Flipping
            if np.random.rand() > 0.5:
                image = cv2.flip(image, 1)
                mask = cv2.flip(mask, 1)

            # Image Vertical Flip
            if np.random.rand() > 0.5:
                image = cv2.flip(image, 0)
                mask = cv2.flip(mask, 0)

            # Rotate the image to a random angle
            if np.random.rand() > 0.5:
                angle = np.random.uniform(-15, 15)
                h, w = image.shape[:2]
                M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
                image = cv2.warpAffine(
                    image, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
                )
                mask = cv2.warpAffine(
                    mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=11
                )

            # Increase image brightness
            if np.random.rand() > 0.5:
                alpha = 0.3 + 1.0 * np.random.rand()
                image = np.clip(image * alpha, 0, 255).astype(np.uint8)

            # Pixel based brightning and darkening
            if np.random.rand() > 0.5:
                gamma = np.random.uniform(0.5, 2.0)
                inv_gamma = 1.0 / gamma
                table = np.array(
                    [((i / 255.0) ** inv_gamma) * 255 for i in range(256)]
                ).astype(np.uint8)
                image = cv2.LUT(image, table)

            # Crop a small part of the image
            if np.random.rand() > 0.5:
                h, w = image.shape[:2]
                cut_h = np.random.randint(20, 60)
                cut_w = np.random.randint(20, 60)
                cy = np.random.randint(0, h - cut_h)
                cx = np.random.randint(0, w - cut_w)
                image[cy : cy + cut_h, cx : cx + cut_w] = 0

            if np.random.rand() > 0.7:
                ksize = np.random.choice([3, 5])
                image = cv2.GaussianBlur(image, (ksize, ksize), 0)

            if np.random.rand() > 0.7:
                image = image.astype(np.int32)
                for c in range(3):
                    shift = np.random.randint(-20, 20)
                    image[:, :, c] = np.clip(image[:, :, c] + shift, 0, 255)
                image = image.astype(np.uint8)

        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
        image = (image - mean) / std

        image = torch.tensor(image).permute(2, 0, 1).float()

        mask = torch.tensor(mask).long()
        # Convert the image and mask to Pytorch tensors
        return image, mask


# test/0001TP_008550.png
# testannot/0001TP_008550.png
