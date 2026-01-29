import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class CSVDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        """
        csv must contain at least:
          - crop_path : path to the cropped image
          - label     : integer class id
        """
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        # Optional sanity checks (fail fast)
        required_cols = {"crop_path", "label"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load image
        img_path = row["crop_path"]
        img = Image.open(img_path).convert("RGB")  # or "L" if you want grayscale

        if self.transform is not None:
            img = self.transform(img)

        # Label
        label = int(row["label"])
        label = torch.tensor(label, dtype=torch.long)

        return img, label
