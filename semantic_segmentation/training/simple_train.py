#!/usr/bin/env python3
"""
simple_train.py — Standalone PyTorch training script for RZDG semantic segmentation.

This file does NOT use mmsegmentation. Every step is written explicitly so you can
follow the code top to bottom without needing to look inside any other library.

The steps are:
    1. Dataset class  — how images and masks are loaded and transformed
    2. Model          — DeepLabV3+ from torchvision (pretrained on COCO)
    3. Loss function  — CrossEntropyLoss with class weights
    4. Optimizer      — SGD with momentum (different LR for backbone vs head)
    5. Training loop  — model.train() → forward → loss → backward → step
    6. Validation     — model.eval() → inference → confusion matrix → mIoU
    7. Checkpoint     — save best model weights to disk

Usage:
    conda activate rzdg_seg
    python semantic_segmentation/simple_train.py \\
        --data_root  semantic_segmentation/data/rzdg_seg \\
        --output_dir semantic_segmentation/simple_results \\
        --epochs 40 \\
        --lr 0.01 \\
        --batch_size 4

Requirements (all in rzdg_seg conda env):
    torch torchvision numpy Pillow
"""

# ── Standard library imports ───────────────────────────────────────────────────
import os               # file path operations: os.path.join, os.makedirs
import glob             # find files matching a pattern: glob.glob('*.png')
import argparse         # parse command-line arguments like --epochs 40
import json             # save results as JSON: json.dump(data, file)
import random           # random.random() for augmentation coin flips

# ── Third-party imports ────────────────────────────────────────────────────────
import numpy as np                               # array operations
from PIL import Image                            # load PNG images

import torch                                     # the core PyTorch library
import torch.nn as nn                            # neural network layers (nn.Module, nn.Conv2d, etc.)
import torch.optim as optim                      # optimizers: SGD, Adam, AdamW
from torch.utils.data import Dataset, DataLoader # base class for datasets + batching utility

import torchvision.transforms as T               # standard image transforms
import torchvision.transforms.functional as TF   # functional API (apply the same crop to image AND mask)
import torchvision.models.segmentation as seg_models  # pre-built segmentation models (DeepLabV3+)


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

NUM_CLASSES = 3   # background=0, barrier=1, road_beacon=2

# Human-readable names, indexed by class ID
CLASS_NAMES = ['background', 'barrier', 'road_beacon']

# Class weights for CrossEntropyLoss.
# Background makes up ~99% of all pixels — if we weight it normally, the model
# learns to predict background everywhere and gets a high accuracy score.
# By down-weighting background (0.1) and up-weighting the rare classes (2.0, 5.0),
# we force the model to care about getting barrier and road_beacon right.
CLASS_WEIGHTS = torch.tensor([0.1, 2.0, 5.0], dtype=torch.float32)

# ImageNet normalisation values — required because our backbone (ResNet-101)
# was pretrained on ImageNet using these exact normalisation parameters.
# If we don't normalise the same way, the pretrained weights won't work correctly.
IMAGENET_MEAN = [0.485, 0.456, 0.406]   # mean per channel (R, G, B)
IMAGENET_STD  = [0.229, 0.224, 0.225]   # std  per channel (R, G, B)

# Pixels labelled 255 are ignored when computing the loss.
# This is useful for crowd/ambiguous regions — we use it just in case.
IGNORE_INDEX = 255


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: DATASET
# Loads image/mask pairs from disk and applies transforms.
# ══════════════════════════════════════════════════════════════════════════════

class RZDGSegDataset(Dataset):
    """
    Dataset for RZDG semantic segmentation.

    Inherits from torch.utils.data.Dataset which requires two methods:
        __len__()       → how many samples are in this dataset?
        __getitem__(i)  → return the i-th sample as (image_tensor, mask_tensor)

    Directory layout expected (created by prepare_dataset.py):
        data_root/
            img_dir/
                train/*.png   ← RGB images (1920 × 1200)
                val/*.png
            ann_dir/
                train/*.png   ← single-channel masks (1920 × 1200), values {0, 1, 2}
                val/*.png
    """

    def __init__(self, data_root: str, split: str, crop_size: int = 512, augment: bool = True):
        """
        Args:
            data_root:  path to the rzdg_seg folder (the one containing img_dir and ann_dir)
            split:      'train' or 'val'
            crop_size:  size of the random square crop applied during training
            augment:    True during training, False during validation
        """
        self.crop_size = crop_size  # save for use in _augment()
        self.augment   = augment    # save for use in __getitem__()

        # ── Find all image and mask files ──────────────────────────────────────
        img_dir = os.path.join(data_root, 'img_dir', split)   # e.g. data/rzdg_seg/img_dir/train
        ann_dir = os.path.join(data_root, 'ann_dir', split)   # e.g. data/rzdg_seg/ann_dir/train

        # sorted() ensures image[i] and mask[i] are always the same frame
        # because both folders have files with the same filenames (e.g. 000042.png)
        self.image_paths = sorted(glob.glob(os.path.join(img_dir, '*.png')))
        self.mask_paths  = sorted(glob.glob(os.path.join(ann_dir, '*.png')))

        # Safety checks — fail early with a clear error rather than a confusing crash later
        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No PNG images found in: {img_dir}")
        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError(
                f"Image count ({len(self.image_paths)}) != mask count ({len(self.mask_paths)}). "
                f"Check that every image has a corresponding mask."
            )

        print(f"[Dataset] split={split:5s}  samples={len(self.image_paths)}")

        # ── Normalisation pipeline (always applied, no randomness) ─────────────
        # T.Compose chains transforms — each transform's output feeds the next one.
        # T.ToTensor():  PIL Image (H, W, 3) uint8 [0–255] → FloatTensor (3, H, W) [0.0–1.0]
        # T.Normalize(): subtracts mean, divides by std, channel by channel
        self.normalize = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        """Returns the total number of image/mask pairs in this dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        """
        Load the idx-th image and mask pair, apply transforms, return as tensors.

        Called automatically by DataLoader once per sample in a batch.

        Returns:
            image  FloatTensor  shape (3, H, W)   — normalised RGB image
            mask   LongTensor   shape (H, W)       — class IDs: 0, 1, or 2
        """
        # ── Load image ─────────────────────────────────────────────────────────
        # PIL.Image.open is lazy — actual pixels loaded when accessed
        # .convert('RGB') forces 3-channel even if the PNG was saved as RGBA or greyscale
        image = Image.open(self.image_paths[idx]).convert('RGB')

        # ── Load mask ──────────────────────────────────────────────────────────
        # Mode 'L' = 8-bit greyscale. Pixel values are 0, 1, or 2.
        # We do NOT .convert() the mask — any conversion would change the pixel values.
        mask = Image.open(self.mask_paths[idx])

        # ── Apply data augmentation (training only) ────────────────────────────
        # During validation we want deterministic results — no random augmentation.
        if self.augment:
            image, mask = self._augment(image, mask)

        # ── Convert image to normalised FloatTensor ───────────────────────────
        # After this: image.shape = (3, H, W), dtype = float32
        image = self.normalize(image)

        # ── Convert mask to LongTensor ────────────────────────────────────────
        # np.array(mask) gives shape (H, W) with dtype uint8 (values 0/1/2)
        # We cast to int64 because CrossEntropyLoss requires Long (= int64) targets
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))

        return image, mask

    def _augment(self, image: Image.Image, mask: Image.Image):
        """
        Apply the same random spatial transforms to both image and mask.

        CRITICAL: image and mask must receive the IDENTICAL spatial transform.
        If we flip the image left-right without flipping the mask, a barrier
        that appears on the left of the image would be labelled on the right —
        the model would learn from wrong information.

        Colour transforms (brightness, contrast) are applied ONLY to the image,
        never to the mask, because mask pixel values encode class IDs, not colours.
        """
        # ── Random horizontal flip (50% probability) ──────────────────────────
        # Road scenes are symmetric — a flipped barrier is still a barrier.
        # random.random() returns a float in [0.0, 1.0). > 0.5 means ~50% chance.
        if random.random() > 0.5:
            image = TF.hflip(image)   # flip image left-right
            mask  = TF.hflip(mask)    # flip mask  left-right (same decision)

        # ── Random crop to crop_size × crop_size ──────────────────────────────
        # Why crop? Full image is 1920×1200 — too large for GPU memory.
        # Random crops also act as augmentation: different patches of the same
        # image expose the model to varied compositions and scales.
        #
        # T.RandomCrop.get_params returns (top, left, height, width) — the crop region.
        # We compute this ONCE then apply the SAME crop to both image and mask.
        i, j, h, w = T.RandomCrop.get_params(image, output_size=(self.crop_size, self.crop_size))
        image = TF.crop(image, i, j, h, w)   # crop image at (i, j), size (h, w)
        mask  = TF.crop(mask,  i, j, h, w)   # same crop region on mask

        # ── Colour jitter (image only) ─────────────────────────────────────────
        # Simulates different lighting conditions: cloudy vs sunny, tunnel vs open road.
        # random.uniform(a, b) returns a random float between a and b.
        brightness_factor = random.uniform(0.8, 1.2)   # ±20% brightness change
        contrast_factor   = random.uniform(0.8, 1.2)   # ±20% contrast change

        image = TF.adjust_brightness(image, brightness_factor)   # multiply pixel values
        image = TF.adjust_contrast(image, contrast_factor)       # adjust dynamic range

        return image, mask


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: MODEL
# DeepLabV3+ with ResNet-101 backbone from torchvision.
# ══════════════════════════════════════════════════════════════════════════════

def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    Build DeepLabV3+ using torchvision's pre-built implementation.

    Architecture:
        Input image (3, H, W)
            ↓
        ResNet-101 backbone (pretrained on ImageNet / COCO)
            ↓ extracts feature maps at multiple resolutions
        ASPP (Atrous Spatial Pyramid Pooling)
            - Runs dilated convolutions with dilation rates [6, 12, 18]
            - Each rate "sees" a different scale of context
            - Concatenated → 1×1 conv → 256 channels
            ↓
        Classifier (1×1 conv)
            → (B, num_classes, H/8, W/8)
            ↓
        Bilinear upsample back to input resolution
            → (B, num_classes, H, W)   ← logit map: one score per class per pixel

    The model also has an auxiliary head (attached partway through the backbone)
    that provides extra gradient signal to early layers during training.
    During inference we only use the main head output.

    Args:
        num_classes:  number of output classes (3 for RZDG)
        pretrained:   if True, loads COCO-pretrained weights for backbone + head

    Returns:
        model (nn.Module) — ready to call as model(images)
                            output: dict with keys 'out' (and 'aux' during training)
    """
    # ── Load pretrained model ──────────────────────────────────────────────────
    # torchvision downloads weights on first call and caches them in ~/.cache/torch/
    # The pretrained model has 21 output classes (Pascal VOC classes like 'car', 'person', ...)
    model = seg_models.deeplabv3_resnet101(
        weights          = 'DEFAULT' if pretrained else None,
        weights_backbone = None,    # backbone weights are bundled with the model weights
        num_classes      = 21,      # will be overridden below
        aux_loss         = True,    # auxiliary head from intermediate backbone feature
    )

    # ── Replace the output classifier head ────────────────────────────────────
    # The pretrained model outputs 21 classes. We need 3.
    # We ONLY replace the final 1×1 conv layer — all other layers keep their
    # pretrained weights (backbone, ASPP). This is called fine-tuning.
    #
    # Why not retrain from scratch? With only 687 images, a randomly initialised
    # model would overfit immediately. Pretrained weights give us a head start:
    # the backbone already detects edges, textures, colours — we only need
    # to map those features to our 3 classes.

    # model.classifier is a Sequential. Its last element is the 1×1 conv.
    in_ch = model.classifier[-1].in_channels   # = 256 (ASPP output channels)
    model.classifier[-1] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
    # nn.Conv2d(256, 3, 1): receives 256-channel feature → outputs 3-channel logit map

    # Replace the auxiliary head too (same idea, different in_channels)
    if model.aux_classifier is not None:
        in_ch_aux = model.aux_classifier[-1].in_channels   # = 256
        model.aux_classifier[-1] = nn.Conv2d(in_ch_aux, num_classes, kernel_size=1)

    return model


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: LOSS FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def build_loss(class_weights: torch.Tensor, device: torch.device) -> nn.Module:
    """
    CrossEntropyLoss with class weights.

    How CrossEntropyLoss works for segmentation:
        Input:  logits   shape (B, C, H, W)   — model output, one score per class per pixel
                targets  shape (B, H, W)       — ground truth class ID per pixel (0, 1, or 2)

        For each pixel independently:
            1. Apply softmax to logits → class probabilities [0.0 – 1.0]
            2. Look up the probability assigned to the TRUE class
            3. Loss = -log(probability_of_true_class)

        If the model is confident and correct:  probability ≈ 1.0 → -log(1.0) = 0.0  (no loss)
        If the model is wrong or uncertain:     probability ≈ 0.1 → -log(0.1) = 2.3  (large loss)

        The class weight multiplies the loss for each pixel by weight[true_class].
        So a wrong road_beacon prediction (weight=5.0) hurts 50× more than a
        wrong background prediction (weight=0.1).

    Args:
        class_weights:  tensor of shape (num_classes,) on CPU — will be moved to device
        device:         torch.device — GPU or CPU

    Returns:
        criterion (nn.Module) — callable: criterion(logits, targets) → scalar loss
    """
    return nn.CrossEntropyLoss(
        weight       = class_weights.to(device),  # move weight tensor to GPU
        ignore_index = IGNORE_INDEX,               # skip pixels labelled 255
        reduction    = 'mean',                     # average loss over all pixels in the batch
    )


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: OPTIMIZER AND LR SCHEDULE
# ══════════════════════════════════════════════════════════════════════════════

def build_optimizer(model: nn.Module, base_lr: float, weight_decay: float) -> optim.Optimizer:
    """
    SGD optimizer with two learning rate groups: backbone (slow) and head (fast).

    Why two groups?
        The backbone (ResNet-101) is already pretrained — it contains valuable
        feature detectors. If we apply a large learning rate, we'll destroy these
        weights ("catastrophic forgetting"). We use 10× lower LR for the backbone
        so it updates gently.

        The head (ASPP + classifier) is randomly initialised — it needs a full LR
        to learn quickly.

    SGD with momentum:
        - Standard gradient descent: w ← w - lr × gradient
        - Momentum adds a "velocity" term that carries previous gradients forward:
          velocity ← 0.9 × velocity + gradient
          w        ← w - lr × velocity
        - This smooths out noisy gradients and helps escape local minima.

    Weight decay (L2 regularisation):
        - Adds a penalty: loss += weight_decay × sum(w²)
        - Equivalent to shrinking weights slightly each step
        - Prevents overfitting: large weights → complex decision boundary → overfit

    Args:
        model:        the nn.Module we want to train
        base_lr:      learning rate for the head layers
        weight_decay: L2 regularisation coefficient

    Returns:
        optimizer (SGD)
    """
    # Collect backbone parameter IDs (to exclude from head group)
    backbone_param_ids = set(id(p) for p in model.backbone.parameters())

    # Separate parameters into two groups
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params     = [p for p in model.parameters()
                       if p.requires_grad and id(p) not in backbone_param_ids]

    param_groups = [
        {'params': backbone_params, 'lr': base_lr * 0.1},  # backbone: 10× slower
        {'params': head_params,     'lr': base_lr},          # head: full LR
    ]

    # Store initial LRs so polynomial decay can scale from the correct base
    for group in param_groups:
        group['initial_lr'] = group['lr']

    return optim.SGD(param_groups, momentum=0.9, weight_decay=weight_decay)


def poly_lr_factor(current_step: int, total_steps: int, power: float = 0.9) -> float:
    """
    Polynomial LR decay factor.

    Returns a multiplier in [0, 1] that reduces the learning rate over training.

    Formula: factor = (1 - current_step / total_steps) ^ power

    At step 0:            factor = 1.0         → full LR
    At step total/2:      factor ≈ 0.5^0.9     → roughly half LR
    At step total-1:      factor ≈ 0.0         → near-zero LR

    Why decay the LR?
        - Early training: large LR makes fast progress towards the optimum
        - Later training: small LR allows fine-grained adjustments without overshooting

    power=0.9 is the standard value used in all DeepLab papers.
    """
    return (1.0 - current_step / total_steps) ** power


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: METRICS (Confusion Matrix → IoU)
# ══════════════════════════════════════════════════════════════════════════════

class ConfusionMatrix:
    """
    Accumulates per-pixel predictions across all validation images.

    A confusion matrix for N classes is an N×N grid where:
        matrix[true_class][predicted_class] = number of pixels

    For our 3 classes (background, barrier, road_beacon):

        predicted →   bg    barrier  beacon
        actual ↓
        bg              TP_bg   FP_b    FP_bc
        barrier         FN_b    TP_b    FP_bc→b
        road_beacon     FN_bc   ...     TP_bc

    From TP, FP, FN we compute:
        IoU (class c) = TP / (TP + FP + FN)
        Acc (class c) = TP / (TP + FN)   ← ignores false positives

    We accumulate across all images before computing metrics so that
    rare classes (road_beacon) are not dominated by images where they appear a lot.
    """

    def __init__(self, num_classes: int):
        """Args: num_classes — number of classes (3 for RZDG)"""
        self.num_classes = num_classes
        # np.zeros initialises all counts to 0
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        """Clear all counts. Call at the start of each validation epoch."""
        self.matrix[:] = 0   # set every element to 0 in-place

    def update(self, pred: np.ndarray, gt: np.ndarray):
        """
        Add predictions from one image to the confusion matrix.

        Args:
            pred:  (H, W) int array — predicted class ID per pixel
            gt:    (H, W) int array — ground truth class ID per pixel

        Implementation note — the bincount trick:
            Instead of looping over all H×W pixels (slow), we encode each
            (gt, pred) pair as a single integer:
                encoded = gt * N + pred
            Then np.bincount counts occurrences of each unique value.
            Reshape to (N, N) → confusion matrix.

            Example (N=3, one pixel):
                gt=1 (barrier), pred=2 (road_beacon)
                encoded = 1*3 + 2 = 5
                bincount position 5 gets incremented
                reshape(3,3): matrix[1][2] += 1  ← FP for road_beacon, FN for barrier
        """
        # Flatten (H, W) → (H*W,) so we can process all pixels at once
        pred_flat = pred.flatten()
        gt_flat   = gt.flatten()

        # Ignore pixels where ground truth is IGNORE_INDEX (255) or out of range
        valid = (gt_flat >= 0) & (gt_flat < self.num_classes)
        pred_flat = pred_flat[valid]   # keep only valid pixels
        gt_flat   = gt_flat[valid]

        # Encode (gt, pred) pairs as single integers
        encoded = gt_flat * self.num_classes + pred_flat

        # Count occurrences of each encoded value
        # minlength ensures the output has exactly num_classes^2 bins
        counts = np.bincount(encoded, minlength=self.num_classes ** 2)

        # Reshape to (N, N) and accumulate into our running matrix
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute_iou(self) -> dict:
        """
        Compute per-class IoU and mIoU (foreground classes only).

        For class c:
            TP = matrix[c, c]               ← correct predictions for class c
            FP = matrix[:, c].sum() - TP    ← other classes predicted as c
            FN = matrix[c, :].sum() - TP    ← class c missed (predicted as other)
            IoU = TP / (TP + FP + FN)

        mIoU = mean over classes 1 and 2 (barrier, road_beacon).
        Background (class 0) is excluded from mIoU because it dominates pixel count
        and inflates the metric — the same convention used in the paper (Table VII).

        Returns:
            dict with keys:
                'per_class': {class_name: iou_percent}
                'mIoU':      float (mean over foreground classes)
        """
        per_class_iou = {}

        for c in range(self.num_classes):
            tp    = self.matrix[c, c]              # true positives: correctly predicted as c
            fp    = self.matrix[:, c].sum() - tp   # false positives: other classes called c
            fn    = self.matrix[c, :].sum() - tp   # false negatives: class c missed

            denom = int(tp + fp + fn)              # total pixels involved in class c
            if denom == 0:
                iou = float('nan')   # class never appeared in val set
            else:
                iou = float(tp) / float(denom) * 100.0   # convert fraction to percentage

            per_class_iou[CLASS_NAMES[c]] = iou

        # mIoU over foreground classes only (index 1 and 2)
        fg_ious = [
            per_class_iou[cls]
            for cls in CLASS_NAMES[1:]                 # skip background
            if not (per_class_iou[cls] != per_class_iou[cls])  # skip NaN
        ]
        miou = float(np.mean(fg_ious)) if fg_ious else float('nan')

        return {'per_class': per_class_iou, 'mIoU': miou}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model:      nn.Module,
    loader:     DataLoader,
    optimizer:  optim.Optimizer,
    criterion:  nn.Module,
    device:     torch.device,
    epoch:      int,
    max_epochs: int,
    total_steps: int,
    current_step_ref: list,   # mutable list [current_step] — lets us update across calls
) -> float:
    """
    One complete pass through the training dataset.

    For each batch:
        1. Move data to GPU
        2. Forward pass: logits = model(images)
        3. Compute loss: CrossEntropy(logits, masks)
        4. Backward pass: compute gradients via backpropagation
        5. Update weights: optimizer.step()
        6. Zero gradients: ready for next batch
        7. Update LR (polynomial decay per step, not per epoch)

    Args:
        current_step_ref:  [int] — a single-element list so we can modify the step
                           counter across epoch calls without making it global.

    Returns:
        Average training loss for this epoch.
    """
    model.train()   # Crucial: sets model to training mode.
    # Effects:
    #   - BatchNorm layers use the current batch's mean/std (not running stats)
    #   - Dropout layers randomly zero activations (regularisation)

    total_loss  = 0.0   # sum of loss values across all batches
    num_batches = 0      # count of batches processed

    for batch_idx, (images, masks) in enumerate(loader):
        # images: FloatTensor (B, 3, H, W)  — normalised RGB
        # masks:  LongTensor  (B, H, W)     — class IDs 0/1/2

        # ── 1. Move to GPU ─────────────────────────────────────────────────────
        # All computation happens on GPU; data starts on CPU (DataLoader loads on CPU)
        images = images.to(device)   # copy image tensor to GPU memory
        masks  = masks.to(device)    # copy mask  tensor to GPU memory

        # ── 2. Forward pass ────────────────────────────────────────────────────
        # model(images) calls model.forward(images) internally.
        # Returns a dict: {'out': main_logits, 'aux': aux_logits}
        # main_logits shape: (B, num_classes, H, W)
        output = model(images)

        # ── 3. Compute loss ────────────────────────────────────────────────────
        # Main loss: between main head logits and ground truth masks
        main_loss = criterion(output['out'], masks)

        # Auxiliary loss: between auxiliary head logits and the SAME ground truth
        # The auxiliary head is attached partway through ResNet-101 and provides
        # an extra learning signal to the backbone's earlier layers.
        # Weight=0.4 means aux contributes 40% as much as the main loss.
        aux_loss  = criterion(output['aux'], masks)
        loss      = main_loss + 0.4 * aux_loss

        # ── 4. Backward pass ───────────────────────────────────────────────────
        # Zero out gradients from the previous batch.
        # WHY? PyTorch accumulates gradients by default — without zeroing, the
        # gradients from batch N would be added to batch N+1, corrupting updates.
        optimizer.zero_grad()

        # Compute gradients: dL/dw for every weight w in the model.
        # PyTorch traces the computation graph built during the forward pass
        # and applies the chain rule (backpropagation) automatically.
        loss.backward()

        # ── 5. Update weights ──────────────────────────────────────────────────
        # Apply one gradient descent step:
        #   w_new = w_old - lr * gradient(w_old)
        # (SGD with momentum uses a smoothed version of the gradient)
        optimizer.step()

        # ── 6. Update LR (polynomial decay) ────────────────────────────────────
        # We decay LR per step (not per epoch) for a smoother schedule.
        factor = poly_lr_factor(current_step_ref[0], total_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['initial_lr'] * factor
        current_step_ref[0] += 1   # increment the shared step counter

        # ── 7. Log progress ────────────────────────────────────────────────────
        total_loss  += loss.item()   # .item() converts 0-dim GPU tensor to Python float
        num_batches += 1

        if batch_idx % 20 == 0:
            curr_lr = optimizer.param_groups[1]['lr']   # head LR (group index 1)
            print(f"  Epoch [{epoch:3d}/{max_epochs}]  "
                  f"Batch [{batch_idx:4d}/{len(loader)}]  "
                  f"Loss: {loss.item():.4f}  LR: {curr_lr:.6f}")

    return total_loss / num_batches   # average loss across all batches in this epoch


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: VALIDATION LOOP
# ══════════════════════════════════════════════════════════════════════════════

def validate(
    model:            nn.Module,
    loader:           DataLoader,
    criterion:        nn.Module,
    device:           torch.device,
    confusion_matrix: ConfusionMatrix,
) -> tuple:
    """
    Run inference on the entire validation set and compute mIoU.

    Differences from training:
        - model.eval() disables BatchNorm training mode and Dropout
        - torch.no_grad() disables gradient tracking (saves GPU memory and time)
        - We do NOT call loss.backward() or optimizer.step()

    Args:
        confusion_matrix:  ConfusionMatrix instance (will be reset before accumulation)

    Returns:
        (avg_val_loss, iou_dict)
            avg_val_loss:  mean CrossEntropy loss over all validation batches
            iou_dict:      output of ConfusionMatrix.compute_iou()
    """
    model.eval()         # Crucial: sets model to evaluation mode (no dropout, running BN stats)
    confusion_matrix.reset()   # Clear previous epoch's counts

    total_loss  = 0.0
    num_batches = 0

    with torch.no_grad():   # Disable gradient computation for this entire block.
        # torch.no_grad() is a context manager — everything inside it:
        #   - Does NOT build a computation graph
        #   - Uses ~half the memory (no gradient buffers allocated)
        #   - Runs faster (no graph bookkeeping)

        for images, masks in loader:
            images = images.to(device)
            masks  = masks.to(device)

            # Forward pass — same as training, but output dict only has 'out' in eval mode
            output = model(images)
            logits = output['out']   # shape: (B, num_classes, H, W)

            # Compute loss for monitoring (we do NOT backpropagate this)
            loss = criterion(logits, masks)
            total_loss  += loss.item()
            num_batches += 1

            # ── Get predicted class per pixel ──────────────────────────────────
            # torch.argmax along the class dimension (dim=1) returns the index of
            # the highest logit score. Shape: (B, num_classes, H, W) → (B, H, W)
            # Example: logits[:, :, 100, 200] = [−1.2, 3.5, 0.8]
            #          argmax → 1  ← predicted as barrier
            pred_classes = torch.argmax(logits, dim=1)   # shape: (B, H, W), dtype=int64

            # ── Update confusion matrix ────────────────────────────────────────
            # Move tensors to CPU first — NumPy cannot work with GPU tensors
            pred_np = pred_classes.cpu().numpy()   # (B, H, W) numpy int64
            gt_np   = masks.cpu().numpy()           # (B, H, W) numpy int64

            # Process each image in the batch independently
            # (batch size might vary for the last batch)
            for b in range(pred_np.shape[0]):
                confusion_matrix.update(pred_np[b], gt_np[b])

    avg_loss    = total_loss / num_batches
    iou_results = confusion_matrix.compute_iou()
    return avg_loss, iou_results


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8: MAIN — ties all steps together
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description='Train DeepLabV3+ on RZDG segmentation (standalone, no mmseg)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--data_root',   default='semantic_segmentation/data/rzdg_seg',
                   help='Folder with img_dir/ and ann_dir/ (created by prepare_dataset.py)')
    p.add_argument('--output_dir',  default='semantic_segmentation/simple_results',
                   help='Where to save checkpoints and metrics JSON')
    p.add_argument('--epochs',      type=int,   default=40,
                   help='Total training epochs')
    p.add_argument('--lr',          type=float, default=0.01,
                   help='Initial learning rate for the head layers')
    p.add_argument('--batch_size',  type=int,   default=4,
                   help='Images per GPU per step')
    p.add_argument('--crop_size',   type=int,   default=512,
                   help='Random square crop size (pixels)')
    p.add_argument('--num_workers', type=int,   default=4,
                   help='Number of parallel DataLoader worker processes')
    p.add_argument('--weight_decay',type=float, default=5e-4,
                   help='L2 weight decay coefficient')
    p.add_argument('--no_pretrain', action='store_true',
                   help='Skip ImageNet pretrained weights (random init, needs more epochs)')
    return p.parse_args()


def main():
    args = parse_args()

    # ── Device setup ──────────────────────────────────────────────────────────
    # torch.device controls where tensors and models live in memory.
    # 'cuda' = NVIDIA GPU (fastest). 'cpu' = system RAM (very slow for training).
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  RZDG Semantic Segmentation — Simple Training Script")
    print(f"{'='*60}")
    print(f"  Device:     {device}")
    if device.type == 'cuda':
        print(f"  GPU:        {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM:       {vram_gb:.1f} GB")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  LR:         {args.lr}")
    print(f"  Crop size:  {args.crop_size}")
    print(f"  Pretrained: {not args.no_pretrain}")
    print()

    # ── Output directory ──────────────────────────────────────────────────────
    # exist_ok=True: do not raise an error if the folder already exists
    os.makedirs(args.output_dir, exist_ok=True)

    # ── 1. Build datasets ─────────────────────────────────────────────────────
    print("[1/7] Building datasets...")
    train_ds = RZDGSegDataset(args.data_root, split='train',
                              crop_size=args.crop_size, augment=True)
    val_ds   = RZDGSegDataset(args.data_root, split='val',
                              crop_size=args.crop_size, augment=False)

    # ── 2. Build data loaders ──────────────────────────────────────────────────
    # DataLoader wraps a Dataset and handles:
    #   batch_size:  how many samples to group into one batch
    #   shuffle:     randomise order each epoch (training only)
    #   num_workers: how many background processes to use for loading
    #                (CPU processes that load images while GPU trains on current batch)
    #   pin_memory:  lock data in CPU memory for faster GPU transfer
    #   drop_last:   skip the last batch if it's smaller than batch_size
    #                (prevents BatchNorm from receiving a batch of size 1)
    print("[2/7] Building data loaders...")
    train_loader = DataLoader(
        train_ds,
        batch_size  = args.batch_size,
        shuffle     = True,               # randomise order each epoch
        num_workers = args.num_workers,
        pin_memory  = (device.type == 'cuda'),
        drop_last   = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = args.batch_size,
        shuffle     = False,              # deterministic order for reproducible eval
        num_workers = args.num_workers,
        pin_memory  = (device.type == 'cuda'),
    )
    print(f"  Train batches: {len(train_loader)}  "
          f"Val batches: {len(val_loader)}")

    # ── 3. Build model ────────────────────────────────────────────────────────
    print("[3/7] Building model (DeepLabV3+ ResNet-101)...")
    model = build_model(NUM_CLASSES, pretrained=not args.no_pretrain)
    model = model.to(device)   # move all weights to GPU memory

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    # ── 4. Build loss function ────────────────────────────────────────────────
    print("[4/7] Building loss function (CrossEntropyLoss with class weights)...")
    criterion = build_loss(CLASS_WEIGHTS, device)
    print(f"  Class weights: bg={CLASS_WEIGHTS[0]:.1f}  "
          f"barrier={CLASS_WEIGHTS[1]:.1f}  beacon={CLASS_WEIGHTS[2]:.1f}")

    # ── 5. Build optimizer ────────────────────────────────────────────────────
    print("[5/7] Building optimizer (SGD with momentum)...")
    optimizer = build_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay)
    print(f"  Backbone LR: {args.lr * 0.1:.5f}  Head LR: {args.lr:.5f}")

    # ── 6. Prepare training tracking ──────────────────────────────────────────
    print("[6/7] Starting training...\n")

    total_steps      = args.epochs * len(train_loader)  # total gradient steps
    current_step_ref = [0]                               # mutable counter (see train_one_epoch)

    confusion_matrix = ConfusionMatrix(NUM_CLASSES)

    # History for saving to JSON
    history = {
        'train_loss': [],   # average training loss per epoch
        'val_loss':   [],   # average validation loss per epoch
        'mIoU':       [],   # mIoU on validation set per epoch
    }

    best_miou      = 0.0   # best validation mIoU seen so far
    best_ckpt_path = None  # path to the checkpoint with best mIoU

    # ── 7. Training loop (the main for-loop) ──────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'─'*60}")
        print(f"  Epoch {epoch} / {args.epochs}")
        print(f"{'─'*60}")

        # ── Train ──────────────────────────────────────────────────────────────
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, epoch, args.epochs, total_steps, current_step_ref,
        )

        # ── Validate ───────────────────────────────────────────────────────────
        val_loss, iou_results = validate(
            model, val_loader, criterion, device, confusion_matrix,
        )

        # ── Print epoch summary ────────────────────────────────────────────────
        print(f"\n  ┌─ Epoch {epoch} Summary ─────────────────────────────┐")
        print(f"  │  Train Loss : {train_loss:.4f}")
        print(f"  │  Val Loss   : {val_loss:.4f}")
        print(f"  │  mIoU       : {iou_results['mIoU']:.2f}%   ← main metric")
        for cls_name, iou_val in iou_results['per_class'].items():
            bar = '█' * int(iou_val / 5) if not (iou_val != iou_val) else ''
            print(f"  │    {cls_name:<15s}: {iou_val:6.2f}%  {bar}")
        print(f"  └────────────────────────────────────────────────────┘")

        # ── Record history ─────────────────────────────────────────────────────
        history['train_loss'].append(round(train_loss, 4))
        history['val_loss'].append(round(val_loss, 4))
        history['mIoU'].append(round(iou_results['mIoU'], 4))

        # ── Save best checkpoint ───────────────────────────────────────────────
        # A checkpoint is a file containing the model's learnable weights (and
        # the optimizer's momentum state) at a point in time. We save the best
        # one so we can later load it for inference or to resume training.
        current_miou = iou_results['mIoU']
        if not (current_miou != current_miou) and current_miou > best_miou:
            # New best! Save a checkpoint.
            best_miou = current_miou

            # Delete previous best checkpoint to save disk space
            if best_ckpt_path and os.path.exists(best_ckpt_path):
                os.remove(best_ckpt_path)

            best_ckpt_path = os.path.join(
                args.output_dir, f'best_epoch_{epoch:03d}_miou{best_miou:.1f}.pth'
            )

            # torch.save serialises a Python dict to disk.
            # model.state_dict() is an OrderedDict of all layer names → weight tensors.
            # optimizer.state_dict() contains the momentum buffers.
            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_miou':            best_miou,
                'args':                 vars(args),
                'iou_results':          iou_results,
            }, best_ckpt_path)

            print(f"\n  [✓] New best mIoU: {best_miou:.2f}% → saved checkpoint:")
            print(f"      {best_ckpt_path}")

    # ── End of training ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best mIoU: {best_miou:.2f}%")
    print(f"  Best checkpoint: {best_ckpt_path}")
    print(f"{'='*60}\n")

    # ── Save training history ──────────────────────────────────────────────────
    history_path = os.path.join(args.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"[✓] Training history saved: {history_path}")

    # ── How to load the best model for inference ───────────────────────────────
    print("\nTo use the best model for inference:")
    print(f"  from semantic_segmentation.simple_train import build_model")
    print(f"  model = build_model(num_classes=3, pretrained=False)")
    print(f"  ckpt  = torch.load('{best_ckpt_path}')")
    print(f"  model.load_state_dict(ckpt['model_state_dict'])")
    print(f"  model.eval()")
    print(f"  with torch.no_grad():")
    print(f"      output = model(image_tensor.unsqueeze(0).to(device))")
    print(f"      pred   = torch.argmax(output['out'], dim=1)")


if __name__ == '__main__':
    # This block runs only when the script is executed directly, not when imported.
    # Usage: python semantic_segmentation/simple_train.py --epochs 40
    main()
