from collections import Counter
import pandas as pd
import torch

class BatchClassBalanceTracker:
    """
    Records label counts per batch, optionally per epoch.
    Call tracker.update(y, epoch, batch_idx) each step.
    At end, call tracker.to_df().
    """
    def __init__(self, num_classes: int | None = None, label_col_prefix: str = "n_cls"):
        self.num_classes = num_classes
        self.label_col_prefix = label_col_prefix
        self.records = []

    @torch.no_grad()
    def update(self, y, epoch: int, batch_idx: int):
        # y: Tensor [B] or list/np array
        if isinstance(y, torch.Tensor):
            y_list = y.detach().cpu().tolist()
        else:
            y_list = list(y)

        counts = Counter(int(v) for v in y_list)
        batch_size = len(y_list)

        rec = {
            "epoch": int(epoch),
            "batch": int(batch_idx),
            "batch_size": int(batch_size),
        }

        # If num_classes known, make stable columns; else only present classes.
        if self.num_classes is not None:
            for c in range(self.num_classes):
                rec[f"{self.label_col_prefix}{c}"] = int(counts.get(c, 0))
        else:
            for c, n in counts.items():
                rec[f"{self.label_col_prefix}{c}"] = int(n)

        # also store proportions (helpful for plotting)
        if self.num_classes is not None:
            for c in range(self.num_classes):
                rec[f"p_cls{c}"] = rec[f"{self.label_col_prefix}{c}"] / batch_size if batch_size else 0.0
        else:
            for c, n in counts.items():
                rec[f"p_cls{c}"] = n / batch_size if batch_size else 0.0

        self.records.append(rec)

    def to_df(self) -> pd.DataFrame:
        df = pd.DataFrame(self.records).fillna(0)

        # Ensure integer count columns stay int-ish after fillna
        for col in df.columns:
            if col.startswith(self.label_col_prefix):
                df[col] = df[col].astype(int)
        return df
