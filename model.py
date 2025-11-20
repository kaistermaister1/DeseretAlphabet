import os
import glob
import json
from typing import List, Tuple

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as T


# =========================
# 1. Charset utilities
# =========================

def build_charset(labels_dir: str) -> List[str]:
    """
    Scan all .txt label files and build a sorted list of characters.
    """
    charset = set()
    for path in glob.glob(os.path.join(labels_dir, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip("\n\r")
            charset.update(list(text))
    charset = sorted(list(charset))
    return charset


# =========================
# 2. Dataset
# =========================

class DeseretOCRDataset(Dataset):
    def __init__(self, images_dir: str, labels_dir: str, char2idx: dict):
        """
        images_dir: path to train/images
        labels_dir: path to train/labels
        char2idx: mapping from character -> int index (1..N); 0 reserved for CTC blank
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.char2idx = char2idx

        # Collect (image_path, label_path) pairs, matching by basename
        image_paths = glob.glob(os.path.join(images_dir, "*.png"))
        self.samples: List[Tuple[str, str]] = []

        for img_path in image_paths:
            basename = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(labels_dir, basename + ".txt")
            if os.path.exists(label_path):
                self.samples.append((img_path, label_path))
            else:
                print(f"[WARN] No label found for image {img_path}, skipping.")

        if not self.samples:
            raise RuntimeError("No training samples found. Check your paths.")

        # NO resizing here: keep original H×W.
        self.transform = T.Compose([
            T.Grayscale(num_output_channels=1),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]

        # Load image (any size), convert to grayscale tensor
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)  # (1, H, W) with original H,W

        # Load label text
        with open(label_path, "r", encoding="utf-8") as f:
            text = f.read().strip("\n\r")

        # Convert characters to indices (skip unknown chars)
        label_indices = [
            self.char2idx[ch] for ch in text if ch in self.char2idx
        ]
        if len(label_indices) == 0:
            raise ValueError(f"Empty label after mapping for {label_path}")

        label_tensor = torch.tensor(label_indices, dtype=torch.long)

        return img, label_tensor


def collate_fn(batch):
    """
    Collate function for DataLoader with variable-size images.

    - Pads all images in the batch to the max height and width in the batch.
    - Returns:
        images: (B, 1, H_max, W_max)
        labels_concat: 1D tensor of all labels concatenated
        label_lengths: (B,) tensor with lengths of each label
    """
    imgs, labels = zip(*batch)  # tuples of tensors

    # Find max height and width
    max_h = max(img.shape[1] for img in imgs)
    max_w = max(img.shape[2] for img in imgs)

    padded_imgs = []
    for img in imgs:
        c, h, w = img.shape
        pad_h = max_h - h
        pad_w = max_w - w
        # pad: (left, right, top, bottom) => only pad on right and bottom
        padded = F.pad(img, (0, pad_w, 0, pad_h))
        padded_imgs.append(padded)

    images = torch.stack(padded_imgs, dim=0)  # (B, 1, H_max, W_max)

    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    labels_concat = torch.cat(labels, dim=0)

    return images, labels_concat, label_lengths


# =========================
# 3. Model (CRNN with arbitrary H×W)
# =========================

class CRNN(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int = 256):
        """
        num_classes: number of output classes (including CTC blank)
        This model supports arbitrary input height/width.
        """
        super().__init__()

        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H/2, W/2

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H/4, W/4

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8, W/4
        )

        # After CNN we will global-average over height, so feature dim is just channels
        self.rnn_input_size = 256  # = CNN output channels (fixed)
        self.rnn = nn.LSTM(
            input_size=self.rnn_input_size,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,  # (T, B, F)
        )

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: (B, 1, H, W) with arbitrary H,W
        conv_out = self.cnn(x)  # (B, C, H', W')
        B, C, H, W = conv_out.size()

        # Global average pool over height (H') -> (B, C, W)
        conv_out = conv_out.mean(dim=2)  # (B, C, W)

        # Re-arrange to (T=W, B, F=C)
        conv_out = conv_out.permute(2, 0, 1)  # (W, B, C)

        rnn_out, _ = self.rnn(conv_out)       # (T, B, 2*hidden)
        logits = self.fc(rnn_out)             # (T, B, num_classes)

        return logits


# =========================
# 4. CTC decoding
# =========================

def ctc_greedy_decode(logits, blank_idx: int, idx2char: dict):
    """
    logits: (T, B, num_classes)
    Returns: list of decoded strings, length B
    """
    log_probs = F.log_softmax(logits, dim=2)
    preds = log_probs.argmax(dim=2)  # (T, B)

    T_seq, B = preds.size()
    decoded = []
    for b in range(B):
        seq = preds[:, b].tolist()
        prev = blank_idx
        chars = []
        for idx in seq:
            if idx != blank_idx and idx != prev:
                ch = idx2char.get(idx, "")
                chars.append(ch)
            prev = idx
        decoded.append("".join(chars))
    return decoded


# =========================
# 5. Training loop
# =========================

def train(
    train_images_dir: str = "train/images",
    train_labels_dir: str = "train/labels",
    test_images_dir: str = "test/images",
    batch_size: int = 8,
    num_epochs: int = 10,
    lr: float = 1e-3,
    device: str = None,
):
    # Device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1) Build charset from training labels
    print("Building charset...")
    charset = build_charset(train_labels_dir)
    print(f"Found {len(charset)} unique characters.")

    # Reserve index 0 for CTC blank; characters start at 1..N
    blank_idx = 0
    char2idx = {ch: i + 1 for i, ch in enumerate(charset)}
    idx2char = {i + 1: ch for i, ch in enumerate(charset)}
    num_classes = len(charset) + 1  # +1 for blank

    # 2) Dataset & DataLoader
    print("Loading dataset...")
    train_dataset = DeseretOCRDataset(
        images_dir=train_images_dir,
        labels_dir=train_labels_dir,
        char2idx=char2idx,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    # 3) Model, loss, optimizer
    model = CRNN(num_classes=num_classes, hidden_size=256).to(device)
    ctc_loss = nn.CTCLoss(blank=blank_idx, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 4) Training
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            images, labels_concat, label_lengths = batch
            images = images.to(device)
            labels_concat = labels_concat.to(device)
            label_lengths = label_lengths.to(device)

            logits = model(images)  # (T, B, num_classes)
            T_seq, B, C = logits.size()

            # Input lengths: width after CNN/height-pooling (T_seq)
            input_lengths = torch.full(
                size=(B,),
                fill_value=T_seq,
                dtype=torch.long,
                device=device,
            )

            log_probs = F.log_softmax(logits, dim=2)

            loss = ctc_loss(log_probs, labels_concat, input_lengths, label_lengths)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(1, num_batches)
        print(f"Epoch {epoch}/{num_epochs} - Train CTC Loss: {avg_loss:.4f}")

        # quick qualitative check
        model.eval()
        with torch.no_grad():
            for batch in train_loader:
                images, labels_concat, label_lengths = batch
                images = images.to(device)
                logits = model(images)
                preds = ctc_greedy_decode(logits, blank_idx=blank_idx, idx2char=idx2char)
                print("Sample predictions (train):")
                for i, pred in enumerate(preds[:3]):
                    print(f"  [{i}] {pred}")
                break  # only first batch

    # 5) Save model and charset
    os.makedirs("artifacts", exist_ok=True)
    model_path = os.path.join("artifacts", "deseret_crnn_nosquish.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Saved model to {model_path}")

    charset_path = os.path.join("artifacts", "charset.json")
    with open(charset_path, "w", encoding="utf-8") as f:
        json.dump({"charset": charset}, f, ensure_ascii=False, indent=2)
    print(f"Saved charset to {charset_path}")

    # 6) Inference on test images (no resizing, just same preprocessing)
    if os.path.isdir(test_images_dir):
        print("Running inference on test images...")
        model.eval()

        test_transform = T.Compose([
            T.Grayscale(num_output_channels=1),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])

        test_image_paths = glob.glob(os.path.join(test_images_dir, "*.png"))
        test_image_paths.sort()

        for img_path in test_image_paths:
            img = Image.open(img_path).convert("RGB")
            img = test_transform(img)  # (1, H, W) original size
            # pad to batch size 1 (no need, but keep shape consistent with training)
            img = img.unsqueeze(0).to(device)  # (1, 1, H, W)

            with torch.no_grad():
                logits = model(img)  # (T, 1, C)
                pred = ctc_greedy_decode(logits, blank_idx=blank_idx, idx2char=idx2char)[0]

            print(f"{os.path.basename(img_path)} -> {pred}")
    else:
        print(f"No test images directory found at {test_images_dir}")


if __name__ == "__main__":
    train(
        train_images_dir="train/images",
        train_labels_dir="train/labels",
        test_images_dir="test/images",
        batch_size=4,   # smaller batch for big images
        num_epochs=10,
        lr=1e-3,
    )
