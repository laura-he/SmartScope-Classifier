import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

def make_weighted_loader_from_csv(
    dataset,
    csv_path: str,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    generator: torch.Generator | None = None,
):
    """
    Creates a DataLoader that samples examples with probability inversely
    proportional to their class frequency (using the CSV 'label' column).

    Returns:
      loader, class_counts_dict, sample_weights_tensor
    """
    df = pd.read_csv(csv_path)

    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column.")

    labels = df["label"].astype(int).to_numpy()

    # count per class
    unique, counts = torch.unique(torch.tensor(labels), return_counts=True)
    class_counts = {int(k.item()): int(v.item()) for k, v in zip(unique, counts)}

    # per-sample weight = 1 / count(label)
    weights = torch.tensor([1.0 / class_counts[int(y)] for y in labels], dtype=torch.double)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),      # typical choice: one epoch ~= dataset size draws
        replacement=True,
        generator=generator,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,               # IMPORTANT: do not also set shuffle=True
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )

    return loader, class_counts, weights
