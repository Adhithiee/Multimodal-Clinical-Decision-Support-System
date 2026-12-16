import os
import sys
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import cv2
import torchxrayvision as xrv

def clean_binary_mask(mask: np.ndarray, keep_largest_n: int = 1) -> np.ndarray:
\
\
\

    if mask.sum() == 0:
        return mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return closed

    areas = stats[1:, cv2.CC_STAT_AREA]
    sorted_indices = np.argsort(areas)[::-1] + 1

    clean_mask = np.zeros_like(closed, dtype=np.uint8)
    for idx in sorted_indices[:keep_largest_n]:
        clean_mask[labels == idx] = 1

    return clean_mask

def resolve_image_path(img_rel_path: str, base_dir: str) -> str:
\
\

    if not img_rel_path or pd.isna(img_rel_path):
        return None

    filename = img_rel_path.replace("\\", "/").split("/")[-1]
    candidates = [
        os.path.join(base_dir, "images", "images_processed", filename),
        os.path.join(base_dir, "images", "processed", filename),
        os.path.join(base_dir, img_rel_path.replace("/", os.sep).replace("\\", os.sep))
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

def create_colored_overlay(img_np: np.ndarray, r_lung: np.ndarray, l_lung: np.ndarray, heart: np.ndarray) -> np.ndarray:
\
\
\
\
\

    if img_np.max() <= 1.0:
        base_gray = (img_np * 255).astype(np.uint8)
    else:
        base_gray = img_np.astype(np.uint8)

    overlay = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)

    overlay[r_lung > 0] = (
        overlay[r_lung > 0] * 0.55 + np.array([230, 180, 40]) * 0.45
    ).astype(np.uint8)

    overlay[l_lung > 0] = (
        overlay[l_lung > 0] * 0.55 + np.array([240, 140, 50]) * 0.45
    ).astype(np.uint8)

    overlay[heart > 0] = (
        overlay[heart > 0] * 0.50 + np.array([60, 60, 230]) * 0.50
    ).astype(np.uint8)

    return overlay

def run_feature_segmentation(limit: int = None, save_visuals: int = 10, batch_size: int = 4):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_csv = os.path.join(base_dir, "processed_dataset.csv")
    out_mask_dir = os.path.join(base_dir, "images", "images_segmented")
    out_vis_dir = os.path.join(base_dir, "images", "segmentation_visualizations")

    os.makedirs(out_mask_dir, exist_ok=True)
    if save_visuals > 0:
        os.makedirs(out_vis_dir, exist_ok=True)

    print("=================================================================")
    print("      PHASE 4B: ANATOMICAL FEATURE SEGMENTATION PIPELINE         ")
    print("=================================================================")

    if not os.path.exists(dataset_csv):
        print(f"Error: Dataset CSV not found at {dataset_csv}")
        return

    df = pd.read_csv(dataset_csv)
    total_records = len(df)
    if limit is not None and limit > 0:
        df = df.head(limit)
        print(f"Target Mode: Fast testing on {len(df)} patient cases (out of {total_records} total)")
    else:
        print(f"Target Mode: Full dataset processing ({total_records} patient encounters)")

    print("\n[Step 1/3] Loading Anatomical Attention U-Net Backbone...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computation Device: {device}")

    try:
        model = xrv.baseline_models.chestx_anatomy.UNetResNet50(weights="weights")
    except Exception as e:
        print(f"Warning: Failed to load local weights: {e}. Downloading standard weights...")
        model = xrv.baseline_models.chestx_anatomy.UNetResNet50(weights="weights")

    model.to(device)
    model.eval()

    targets = xrv.baseline_models.chestx_anatomy.TARGETS
    r_lung_idx = targets.index("right lung")
    l_lung_idx = targets.index("left lung")
    heart_idx = targets.index("heart")

    print(f"Target Anatomical Channels -> Right Lung [{r_lung_idx}], Left Lung [{l_lung_idx}], Heart [{heart_idx}]")

    print("\n[Step 2/3] Performing Anatomical Segmentation & Post-Processing...")
    processed_count = 0
    skipped_count = 0
    visuals_saved = 0

    pbar = tqdm(df.iterrows(), total=len(df), desc="Segmenting CXRs", unit="case")

    for _, row in pbar:
        uid = row["uid"]
        frontal_path_rel = row.get("frontal_images", "")
        img_path = resolve_image_path(frontal_path_rel, base_dir)

        if img_path is None or not os.path.exists(img_path):
            skipped_count += 1
            continue

        try:

            img_pil = Image.open(img_path).convert("L")
            img_np = np.array(img_pil, dtype=np.float32)

            img_norm = xrv.datasets.normalize(img_np, 255)
            img_tensor = torch.from_numpy(img_norm)[None, None, ...].float().to(device)

            with torch.no_grad():
                preds = model(img_tensor)

            r_lung_prob = preds[0, r_lung_idx].sigmoid().cpu().numpy()
            l_lung_prob = preds[0, l_lung_idx].sigmoid().cpu().numpy()
            heart_prob = preds[0, heart_idx].sigmoid().cpu().numpy()

            r_lung_raw = (r_lung_prob > 0.5).astype(np.uint8)
            l_lung_raw = (l_lung_prob > 0.5).astype(np.uint8)
            heart_raw = (heart_prob > 0.5).astype(np.uint8)

            r_lung_clean = clean_binary_mask(r_lung_raw, keep_largest_n=1)
            l_lung_clean = clean_binary_mask(l_lung_raw, keep_largest_n=1)
            heart_clean = clean_binary_mask(heart_raw, keep_largest_n=1)

            mask_rgb = np.zeros((512, 512, 3), dtype=np.uint8)
            mask_rgb[:, :, 0] = r_lung_clean * 255
            mask_rgb[:, :, 1] = l_lung_clean * 255
            mask_rgb[:, :, 2] = heart_clean * 255

            out_mask_path = os.path.join(out_mask_dir, f"{uid}_mask.png")
            cv2.imwrite(out_mask_path, cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))

            if visuals_saved < save_visuals:
                overlay_bgr = create_colored_overlay(img_np, r_lung_clean, l_lung_clean, heart_clean)
                vis_path = os.path.join(out_vis_dir, f"{uid}_overlay.png")
                cv2.imwrite(vis_path, overlay_bgr)
                visuals_saved += 1

            processed_count += 1

        except Exception as err:
            pbar.write(f"Error processing UID {uid}: {err}")
            skipped_count += 1

    print("\n[Step 3/3] Segmentation Execution Summary:")
    print(f" • Successfully Segmented Masks: {processed_count}")
    print(f" • Skipped / Missing Images:    {skipped_count}")
    print(f" • Anatomical Masks Saved To:    {out_mask_dir}")
    if save_visuals > 0:
        print(f" • Visual Overlays Saved To:    {out_vis_dir} ({visuals_saved} previews)")
    print("=================================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Anatomical Feature Segmentation for Chest X-rays.")
    parser.add_argument("--limit", type=int, default=None, help="Process first N samples for rapid testing.")
    parser.add_argument("--save-visuals", type=int, default=10, help="Number of preview overlay images to export.")
    args = parser.parse_args()

    run_feature_segmentation(limit=args.limit, save_visuals=args.save_visuals)
