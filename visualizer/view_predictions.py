import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

@torch.no_grad()
def preview_predictions(
    model,
    dataset,
    device,
    label_map,
    out_dir,
    n_show=36,
    batch_size=64,
    num_workers=4,
    mode="worst",          # "worst", "lowconf", "random", "class"
    target_class=None,     # int, only used if mode="class"
    seed=0,
):
    """
    Saves:
      - predictions_preview.csv
      - predictions_preview_grid.png
    """
    model.eval()
    os.makedirs(out_dir, exist_ok=True)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    rows = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)

        conf, pred = probs.max(dim=1)

        rows.append(pd.DataFrame({
            "true": y.cpu().numpy(),
            "pred": pred.cpu().numpy(),
            "conf": conf.cpu().numpy(),
        }))

    df = pd.concat(rows, ignore_index=True)

    # Add human-readable labels
    df["true_name"] = df["true"].map(lambda i: label_map.get(int(i), str(int(i))))
    df["pred_name"] = df["pred"].map(lambda i: label_map.get(int(i), str(int(i))))
    df["correct"] = (df["true"] == df["pred"])
    df["error"] = (1.0 - df["conf"])  # convenient metric for sorting

    # Choose which examples to display
    rng = np.random.default_rng(seed)
    if mode == "worst":
        # wrong + highest confidence (i.e., most confidently wrong)
        pick = df[~df["correct"]].copy()
        pick = pick.sort_values(["conf"], ascending=False)
    elif mode == "lowconf":
        pick = df.copy().sort_values(["conf"], ascending=True)
    elif mode == "class":
        if target_class is None:
            raise ValueError("mode='class' requires target_class=int")
        pick = df[df["true"] == int(target_class)].copy().sort_values(["conf"], ascending=True)
    elif mode == "random":
        pick = df.sample(n=min(n_show, len(df)), random_state=seed)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pick = pick.head(n_show).copy()
    pick["idx"] = pick.index  # dataset index

    # Save CSV
    csv_path = os.path.join(out_dir, "predictions_preview.csv")
    pick.reset_index(drop=True).to_csv(csv_path, index=False)

    # Make a grid image
    n = len(pick)
    cols = int(np.ceil(np.sqrt(n)))
    rows_n = int(np.ceil(n / cols))

    plt.figure(figsize=(3.2 * cols, 3.2 * rows_n))

    for j, r in enumerate(pick.itertuples(index=False)):
        idx = int(r.idx)
        img, y = dataset[idx]  # img is Tensor if your transform includes ToTensor()

        # convert tensor -> HWC for matplotlib
        if torch.is_tensor(img):
            im = img.detach().cpu()
            if im.ndim == 3 and im.shape[0] in (1, 3):
                im = im.permute(1, 2, 0)
            im = im.numpy()
            if im.shape[-1] == 1:
                im = im[..., 0]

        ax = plt.subplot(rows_n, cols, j + 1)
        ax.imshow(im, cmap="gray" if (im.ndim == 2) else None)
        ax.axis("off")

        title = (
            f"T: {r.true_name}\n"
            f"P: {r.pred_name} ({float(r.conf):.2f})"
        )
        # highlight wrong ones
        if not bool(r.correct):
            ax.set_title(title, fontsize=10)
            for spine in ax.spines.values():
                spine.set_edgecolor("red")
                spine.set_linewidth(3)
        else:
            ax.set_title(title, fontsize=10)

    plt.tight_layout()
    grid_path = os.path.join(out_dir, "predictions_preview_grid.png")
    plt.savefig(grid_path, dpi=200)
    plt.close()

    print(f"Saved: {csv_path}")
    print(f"Saved: {grid_path}")
    return pick
