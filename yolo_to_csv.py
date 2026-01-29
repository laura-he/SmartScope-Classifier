from pathlib import Path
import csv
from config.config import load_config
import argparse

def yolo_txt_to_csv(
    label_dir,
    output_csv,
    image_ext=".png",
):
    """
    Convert YOLO .txt files into a CSV manifest.

    CSV columns:
      image_path, class, cx, cy, w, h

    Parameters
    ----------
    label_dir : str or Path
        Directory containing YOLO .txt files
    output_csv : str or Path
        Output CSV path
    image_ext : str
        Image extension (used to infer image path)
    """
    label_dir = Path(label_dir)
    output_csv = Path(output_csv)

    rows = []

    for txt_file in sorted(label_dir.glob("*.txt")):
        stem = txt_file.stem
        parent = txt_file.parent.parent
        image_path = parent / (stem + image_ext)  # relative path

        with open(txt_file, "r") as f:
            for line_idx, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                cls, cx, cy, w, h = map(float, parts)

                rows.append([
                    image_path,
                    int(cls),
                    cx,
                    cy,
                    w,
                    h,
                ])

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label", "cx", "cy", "w", "h"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_csv}")

def main(cfg_path):
    cfg = load_config(cfg_path)
    # Convert train
    yolo_txt_to_csv(
        label_dir=cfg.yolo_train_label_dir,
        output_csv=cfg.train_output_csv,
        image_ext=cfg.image_ext
    )
    
    # Convert val
    yolo_txt_to_csv(
        label_dir=cfg.yolo_val_label_dir,
        output_csv=cfg.val_output_csv,
        image_ext=cfg.image_ext
    )
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, help="Path to YAML config file", required=True)
    args = parser.parse_args()
    
    main(args.config_yaml)