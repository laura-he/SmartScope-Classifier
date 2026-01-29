import argparse
import sys
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset.csv_dataset import CSVDataset
from dataset.weighted_loader import make_weighted_loader_from_csv
from dataset.class_balance_tracker import BatchClassBalanceTracker
from model import models
from config.config import load_config
import eval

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
    
    train_dataset = CSVDataset(cfg.data.train_csv, transform=transform)
    val_dataset   = CSVDataset(cfg.data.val_csv, transform=transform)

    train_dataloader, class_counts, sample_weights = make_weighted_loader_from_csv(
        dataset=train_dataset,
        csv_path=cfg.data.train_csv,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
    )
    
    print(f"Class counts: {class_counts}")
    
    num_classes = max(class_counts.keys()) + 1
    tracker = BatchClassBalanceTracker(num_classes=num_classes)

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

    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    loss_fn = nn.CrossEntropyLoss()
    
    os.makedirs(cfg.output.out_dir, exist_ok=True)
    train_losses = []
    val_losses = []
    val_accs = []
    best_val_acc = 0.0
    best_val_acc_epoch = -1
    n_epochs_no_improve = 0
    
    for epoch in range(cfg.training.epochs):
        train_loss = 0
        model.train()
        for batch_idx, (x, y) in enumerate(train_dataloader):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            train_loss = loss.item()
            train_losses.append(train_loss)
            loss.backward()
            opt.step()
            
            tracker.update(y, epoch=epoch, batch_idx=batch_idx)

        # Evaluate on validation set
        val_acc, val_loss = eval.evaluate_accuracy(model, val_dataloader, device)
        val_accs.append(val_acc)
        val_losses.append(val_loss)
        
        print("Epoch {:03d}: Train Loss: {:.4f}, Val Acc: {:.4f}, Val Loss: {:.4f}".format(
                epoch, train_loss, val_acc, val_loss))
        
        if val_acc > best_val_acc:
            n_epochs_no_improve = 0
            best_val_acc = val_acc
            best_val_acc_epoch = epoch
            # Save best model checkpoint
            torch.save(
                {"model": model.state_dict(), "config": vars(cfg)},
                os.path.join(cfg.output.out_dir, "best_model.pt"),
            )
        else:
            n_epochs_no_improve += 1
            
        if n_epochs_no_improve >= cfg.training.early_stopping_patience:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

        # print(f"epoch {epoch:03d} done")
    
    # Save batch class balance tracking CSV
    balance_df = tracker.to_df()
    balance_df.to_csv(os.path.join(cfg.output.out_dir, "batch_class_balance.csv"), index=False)
    plot_balance_tracker(balance_df, num_classes, label_map, cfg.output.out_dir)
    
    # Save train loss plot
    plot(
        train_losses,
        title="Training Loss",
        xlabel="Iteration",
        ylabel="Loss",
        filepath=os.path.join(cfg.output.out_dir, "train_loss.png"),
    )
    
    # Save validation loss plot
    plot(
        val_losses,
        title="Validation Loss",
        xlabel="Epoch",
        ylabel="Loss",
        filepath=os.path.join(cfg.output.out_dir, "val_loss.png"),
    )
    
    # Save validation accuracy plot
    plot(
        val_accs,
        title="Validation Accuracy",
        xlabel="Epoch",
        ylabel="Accuracy",
        filepath=os.path.join(cfg.output.out_dir, "val_accuracy.png"),
    )
    
    # Save confusion matrix
    class_names = [
        label_map.get(i, str(i)) for i in range(cfg.model.n_classes)
    ]
    cm = eval.confusion_matrix(
        model, 
        val_dataloader, 
        device, 
        n_classes=cfg.model.n_classes
    )
    eval.save_confusion_matrix_plot(
        cm,
        out_path=os.path.join(cfg.output.out_dir, "confusion_matrix.png"),
        class_names=class_names,
    )
    
    # Save model checkpoint
    torch.save(
        {"model": model.state_dict(), "config": vars(cfg)},
        os.path.join(cfg.output.out_dir, "model.pt"),
    )

def plot(arr, title, xlabel, ylabel, filepath):
    plt.figure(figsize=(10, 6))
    plt.plot(arr)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(filepath)
    plt.close()
    return

def plot_balance_tracker(df, num_classes, label_map, output_dir):
    """
    Given a BatchClassBalanceTracker.to_df() DataFrame, plot class proportions
    over batches and save to output_dir.
    """
    x = df.index

    for c in range(num_classes):
        col = f"p_cls{c}"
        if col in df.columns:
            label = label_map.get(c, f"class {c}")
            plt.plot(x, df[col], label=label)

    plt.xlabel("Batch Index")
    plt.ylabel("Fraction of Batch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "class_balance_over_batches.png"))
    plt.close()
    return
    # plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, help="Path to YAML config file", required=True)
    args = parser.parse_args()
    
    main(args.config_yaml)