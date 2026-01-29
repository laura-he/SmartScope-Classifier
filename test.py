import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset.csv_dataset import CSVDataset
from model import models
from config.config import load_config
import eval


@torch.no_grad()
def collect_predictions(model, dataloader, device):
    model.eval()
    y_true_list, y_pred_list, conf_list, probs_list = [], [], [], []

    for x, y in dataloader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)

        conf, pred = probs.max(dim=1)

        y_true_list.append(y.cpu().numpy())
        y_pred_list.append(pred.cpu().numpy())
        conf_list.append(conf.cpu().numpy())
        probs_list.append(probs.cpu().numpy())

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    conf = np.concatenate(conf_list)
    probs = np.concatenate(probs_list)
    return y_true, y_pred, conf, probs


def confusion_matrix_np(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def save_confusion_matrix_plot(cm, out_path, class_names, normalize=False):
    cm_plot = cm.astype(float)
    if normalize:
        row_sums = cm_plot.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_plot, row_sums, out=np.zeros_like(cm_plot), where=row_sums != 0)

    n = cm.shape[0]
    plt.figure(figsize=(0.8 * n + 4, 0.8 * n + 3))
    plt.imshow(cm_plot)
    plt.colorbar()
    plt.xticks(range(n), class_names, rotation=45, ha="right")
    plt.yticks(range(n), class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix" + (" (Normalized)" if normalize else ""))

    # annotate
    for i in range(n):
        for j in range(n):
            txt = f"{cm_plot[i, j]:.2f}" if normalize else f"{cm[i, j]}"
            plt.text(j, i, txt, ha="center", va="center", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def per_class_metrics(y_true, y_pred, n_classes):
    eps = 1e-12
    rows = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        support = np.sum(y_true == c)

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)

        rows.append(
            {"class_id": c, "support": int(support), "precision": precision, "recall": recall, "f1": f1}
        )
    return pd.DataFrame(rows)


def save_per_class_metrics_plot(metrics_df, class_names, out_path):
    x = np.arange(len(class_names))
    width = 0.25

    plt.figure(figsize=(max(10, 0.8 * len(class_names) + 4), 6))
    plt.bar(x - width, metrics_df["precision"].values, width, label="Precision")
    plt.bar(x,         metrics_df["recall"].values,    width, label="Recall")
    plt.bar(x + width, metrics_df["f1"].values,        width, label="F1")
    plt.xticks(x, class_names, rotation=45, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Per-class Metrics")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_confidence_hist(conf, correct_mask, out_path):
    plt.figure(figsize=(10, 6))
    plt.hist(conf[correct_mask], bins=30, alpha=0.7, label="Correct")
    plt.hist(conf[~correct_mask], bins=30, alpha=0.7, label="Incorrect")
    plt.xlabel("Max softmax confidence")
    plt.ylabel("Count")
    plt.title("Confidence (Correct vs Incorrect)")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_worst_mistakes_grid(val_dataset, y_true, y_pred, conf, class_names, out_path, n_show=36):
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        return

    # Most confidently wrong
    wrong_sorted = wrong[np.argsort(-conf[wrong])]
    pick = wrong_sorted[:n_show]

    cols = int(np.ceil(np.sqrt(len(pick))))
    rows = int(np.ceil(len(pick) / cols))

    plt.figure(figsize=(3.2 * cols, 3.2 * rows))
    for j, idx in enumerate(pick):
        # assumes your CSVDataset keeps df with crop_path
        img_path = val_dataset.df.iloc[int(idx)]["crop_path"]
        img = Image.open(img_path).convert("RGB")

        ax = plt.subplot(rows, cols, j + 1)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"T: {class_names[int(y_true[idx])]}\nP: {class_names[int(y_pred[idx])]} ({conf[idx]:.2f})",
            fontsize=9,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor("red")
            spine.set_linewidth(3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    
    
def save_best_predictions_per_class(
    val_dataset,
    y_true,
    y_pred,
    conf,
    class_names,
    out_path,
    k_per_class=5,
):
    """
    Save a grid of the top-K most confident correct predictions per class.
    One row per class.
    """
    n_classes = len(class_names)

    picks = []  # list of lists (one per class)

    for c in range(n_classes):
        # indices where prediction is correct AND class == c
        idxs = np.where((y_true == c) & (y_pred == c))[0]
        if len(idxs) == 0:
            picks.append([])
            continue

        # sort by descending confidence
        idxs_sorted = idxs[np.argsort(-conf[idxs])]
        picks.append(idxs_sorted[:k_per_class])

    # figure layout
    rows = n_classes
    cols = max(len(p) for p in picks) if picks else k_per_class

    plt.figure(figsize=(3.2 * cols, 2.8 * rows))

    plot_idx = 1
    for c in range(n_classes):
        for j, idx in enumerate(picks[c]):
            img_path = val_dataset.df.iloc[int(idx)]["crop_path"]
            img = Image.open(img_path).convert("RGB")

            ax = plt.subplot(rows, cols, plot_idx)
            ax.imshow(img)
            ax.axis("off")

            ax.set_title(
                f"{class_names[c]}\nconf={conf[idx]:.2f}",
                fontsize=9,
            )

            # green border = correct
            for spine in ax.spines.values():
                spine.set_edgecolor("green")
                spine.set_linewidth(3)

            plot_idx += 1

        # fill empty cells if this class has < k_per_class
        for _ in range(len(picks[c]), cols):
            ax = plt.subplot(rows, cols, plot_idx)
            ax.axis("off")
            plot_idx += 1

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()



def main_eval(
    model,
    val_dataset,
    val_dataloader,
    device,
    out_dir,
    label_map,
    n_classes,
):
    """
    Run full evaluation + visualization suite and write results to out_dir.
    Returns:
        pred_df, metrics_df, cm
    """
    os.makedirs(out_dir, exist_ok=True)

    class_names = [label_map.get(i, str(i)) for i in range(n_classes)]

    # 1) collect predictions
    y_true, y_pred, conf, probs = collect_predictions(model, val_dataloader, device)
    correct = (y_true == y_pred)

    # 2) save predictions CSV (one row per sample)
    pred_df = pd.DataFrame({
        "true": y_true.astype(int),
        "pred": y_pred.astype(int),
        "conf": conf.astype(float),
        "true_name": [class_names[int(i)] for i in y_true],
        "pred_name": [class_names[int(i)] for i in y_pred],
        "correct": correct.astype(bool),
    })

    pred_csv_path = os.path.join(out_dir, "val_predictions.csv")
    pred_df.to_csv(pred_csv_path, index=False)

    # 3) confusion matrices
    cm = confusion_matrix_np(y_true, y_pred, n_classes)
    save_confusion_matrix_plot(
        cm,
        out_path=os.path.join(out_dir, "confusion_matrix_counts.png"),
        class_names=class_names,
        normalize=False,
    )
    save_confusion_matrix_plot(
        cm,
        out_path=os.path.join(out_dir, "confusion_matrix_normalized.png"),
        class_names=class_names,
        normalize=True,
    )

    # 4) per-class metrics (CSV + plot)
    metrics_df = per_class_metrics(y_true, y_pred, n_classes)
    metrics_df["class_name"] = [class_names[int(i)] for i in metrics_df["class_id"].values]
    metrics_csv_path = os.path.join(out_dir, "per_class_metrics.csv")
    metrics_df.to_csv(metrics_csv_path, index=False)

    save_per_class_metrics_plot(
        metrics_df,
        class_names=class_names,
        out_path=os.path.join(out_dir, "per_class_metrics.png"),
    )

    # 5) confidence plot
    save_confidence_hist(
        conf,
        correct_mask=correct,
        out_path=os.path.join(out_dir, "confidence_correct_vs_incorrect.png"),
    )

    # 6) worst mistakes grid
    save_worst_mistakes_grid(
        val_dataset,
        y_true, y_pred, conf,
        class_names=class_names,
        out_path=os.path.join(out_dir, "worst_mistakes_grid.png"),
        n_show=36,
    )
    
    # 7) best predictions grid
    save_best_predictions_per_class(
        val_dataset,
        y_true, y_pred, conf,
        class_names=class_names,
        out_path=os.path.join(out_dir, "best_pred_grid.png"),
        k_per_class=10,
    )

    print(f"[eval] wrote: {pred_csv_path}")
    print(f"[eval] wrote: {metrics_csv_path}")
    print(f"[eval] wrote plots to: {out_dir}")

    return pred_df, metrics_df, cm


def main(cfg_path):
    cfg = load_config(cfg_path)
    
    # Label map
    label_map = {int(k): v for k, v in vars(cfg.labels).items()}
    
    print("Label map:")
    for k in sorted(label_map):
        print(f"  {k}: {label_map[k]}")

    device = cfg.training.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        
    transform = transforms.Compose([
        transforms.Resize((cfg.training.img_size, cfg.training.img_size)),
        transforms.ToTensor(),
    ])
    
    val_dataset = CSVDataset(cfg.data.val_csv, transform=transform)
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    encoder = models.build_simsiam_resnet_encoder(dim=cfg.model.feat_dim)
    encoder = models.load_simsiam_encoder_weights(encoder, cfg.model.encoder_ckpt)
    model = models.SimSiamEncoderClassifier(
        encoder=encoder,
        feat_dim=cfg.model.feat_dim,
        n_classes=cfg.model.n_classes,
        freeze_encoder=cfg.model.freeze_encoder,
    ).to(device)
    ckpt = torch.load(cfg.eval.model_ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded model weights from: {cfg.eval.model_ckpt}")
    
    out_dir = cfg.eval.out_dir
    n_classes = cfg.model.n_classes
    
    pred_df, metrics_df, cm = main_eval(
        model=model,
        val_dataset=val_dataset,
        val_dataloader=val_dataloader,
        device=device,
        out_dir=out_dir,
        label_map=label_map,
        n_classes=n_classes,
    )
    
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, help="Path to YAML config file", required=True)
    args = parser.parse_args()
    
    main(args.config_yaml)