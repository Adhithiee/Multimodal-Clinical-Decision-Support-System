import os
import json
import torch
import numpy as np
import pandas as pd

def verify_all_extracted_features():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    features_dir = os.path.join(base_dir, "extracted_features")
    dataset_csv = os.path.join(base_dir, "processed_dataset.csv")

    print("=================================================================")
    print("      MULTIMODAL FEATURE EXTRACTION & GROUND-TRUTH AUDIT         ")
    print("=================================================================")

    if not os.path.exists(dataset_csv):
        print(f"Error: Master dataset not found at {dataset_csv}")
        return

    df = pd.read_csv(dataset_csv)
    n_expected = len(df)
    print(f"Master Dataset Sample Count: {n_expected} patient encounters\n")

    img_feat_path = os.path.join(features_dir, "image_features.pt")
    if os.path.exists(img_feat_path):
        print("--- 1. Image Features Verification ---")
        img_data = torch.load(img_feat_path, weights_only=False)
        if isinstance(img_data, dict):
            for k, v in img_data.items():
                if isinstance(v, torch.Tensor):
                    has_nan = bool(torch.isnan(v).any())
                    print(f" • Key '{k}': Tensor Shape = {list(v.shape)}, dtype = {v.dtype}, NaN Check = {'FAILED (Contains NaNs)' if has_nan else 'PASSED (0 NaNs)'}")
        elif isinstance(img_data, torch.Tensor):
            has_nan = bool(torch.isnan(img_data).any())
            print(f" • Image Tensor: Shape = {list(img_data.shape)}, NaN Check = {'FAILED' if has_nan else 'PASSED'}")
    else:
        print("--- 1. Image Features: Not found in extracted_features/ ---")

    text_feat_path = os.path.join(features_dir, "text_features.pt")
    if os.path.exists(text_feat_path):
        print("\n--- 2. Clinical Text Features Verification ---")
        text_data = torch.load(text_feat_path, weights_only=False)
        if isinstance(text_data, dict):
            for k, v in text_data.items():
                if isinstance(v, torch.Tensor):
                    has_nan = bool(torch.isnan(v).any())
                    print(f" • Key '{k}': Tensor Shape = {list(v.shape)}, dtype = {v.dtype}, NaN Check = {'FAILED (Contains NaNs)' if has_nan else 'PASSED (0 NaNs)'}")
                elif isinstance(v, list):
                    print(f" • Key '{k}': List of length {len(v)}")
    else:
        print("\n--- 2. Text Features: Not found in extracted_features/ ---")

    target_labels_path = os.path.join(features_dir, "target_labels.pt")
    if os.path.exists(target_labels_path):
        print("\n--- 3. Ground-Truth Target Label Vector Audit ---")
        y = torch.load(target_labels_path, weights_only=False)
        print(f" • Label Vector Tensor Shape: {list(y.shape)}")

        target_classes = [
            "Normal / No Finding",
            "Cardiomegaly",
            "Pleural Effusion",
            "Pulmonary Atelectasis",
            "Consolidation / Infiltrate / Pneumonia",
            "Pulmonary Edema",
            "Opacity / Granuloma / Nodule",
            "Degenerative / Thoracic Spine"
        ]

        pos_counts = y.sum(dim=0).numpy()
        prev = (pos_counts / n_expected) * 100

        label_df = pd.DataFrame({
            "Idx": range(8),
            "Target Pathology": target_classes,
            "Positive Count": pos_counts,
            "Prevalence (%)": np.round(prev, 2)
        })
        print(label_df.to_string(index=False))

        conflicts = ((y[:, 0] == 1) & (y[:, 1:].sum(dim=1) > 0)).sum().item()
        all_zeros = (y.sum(dim=1) == 0).sum().item()
        print(f"\n • Invariant 1 (Normal vs Abnormal Conflict Count): {conflicts} (Should be 0)")
        print(f" • Invariant 2 (Unassigned / Out-of-Vocabulary Rows): {all_zeros} ({all_zeros/n_expected*100:.2f}%)")

    splits_path = os.path.join(features_dir, "dataset_splits.json")
    if os.path.exists(splits_path):
        print("\n--- 4. Anti-Leakage Split Partition Verification ---")
        with open(splits_path, "r") as f:
            splits = json.load(f)
        train_uids = set(splits["train_uids"])
        val_uids = set(splits["val_uids"])
        test_uids = set(splits["test_uids"])

        train_val_overlap = len(train_uids.intersection(val_uids))
        train_test_overlap = len(train_uids.intersection(test_uids))
        val_test_overlap = len(val_uids.intersection(test_uids))

        print(f" • Train Patients: {len(train_uids)} ({len(train_uids)/n_expected*100:.1f}%)")
        print(f" • Val Patients:   {len(val_uids)} ({len(val_uids)/n_expected*100:.1f}%)")
        print(f" • Test Patients:  {len(test_uids)} ({len(test_uids)/n_expected*100:.1f}%)")
        print(f" • Anti-Leakage Integrity (Overlap Check): {'PASSED (Zero Overlap)' if (train_val_overlap + train_test_overlap + val_test_overlap == 0) else 'FAILED (Data Leaked!)'}")

    print("\n=================================================================")
    print("                    AUDIT COMPLETED                             ")
    print("=================================================================")

if __name__ == "__main__":
    verify_all_extracted_features()
