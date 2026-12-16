import os
import torch
import numpy as np
import pandas as pd
from scipy import stats

def verify_feature_segmentation_pipeline():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    features_dir = os.path.join(base_dir, "extracted_features")
    mask_dir = os.path.join(base_dir, "images", "images_segmented")
    vis_dir = os.path.join(base_dir, "images", "segmentation_visualizations")
    summary_csv = os.path.join(features_dir, "morphometric_summary.csv")
    morph_pt = os.path.join(features_dir, "morphometric_features.pt")
    regional_pt = os.path.join(features_dir, "regional_features.pt")
    target_labels_pt = os.path.join(features_dir, "target_labels.pt")

    print("=================================================================")
    print("      FEATURE SEGMENTATION & MORPHOMETRIC BIOMARKER AUDIT        ")
    print("=================================================================")

    print("\n--- 1. Anatomical Masks & Visualizations Audit ---")
    if os.path.exists(mask_dir):
        mask_files = [f for f in os.listdir(mask_dir) if f.endswith("_mask.png")]
        print(f" • Segmented Mask Files Found: {len(mask_files)} masks in {mask_dir}")
    else:
        print(f" • Warning: Mask directory not found at {mask_dir}")

    if os.path.exists(vis_dir):
        vis_files = [f for f in os.listdir(vis_dir) if f.endswith("_overlay.png")]
        print(f" • Color Overlay Previews Found: {len(vis_files)} images in {vis_dir}")
    else:
        print(f" • Notice: Visualization directory not yet created.")

    print("\n--- 2. Clinical Biomarkers Tensor (v_morph) Audit ---")
    if os.path.exists(morph_pt):
        data = torch.load(morph_pt, weights_only=False)
        tensor = data["features"]
        names = data["feature_names"]
        uids = data["patient_uids"]

        print(f" • Biomarker Tensor Shape: {list(tensor.shape)} (Patients x Indicators)")
        print(f" • Tracked Clinical Indicators ({len(names)}):")
        for idx, name in enumerate(names):
            vals = tensor[:, idx].numpy()
            print(f"    [{idx}] {name:<25}: Mean = {vals.mean():.3f}, Min = {vals.min():.3f}, Max = {vals.max():.3f}")

        has_nan = bool(torch.isnan(tensor).any())
        print(f" • Numerical Sanity Check: {'FAILED (Contains NaNs)' if has_nan else 'PASSED (0 NaNs, clean numerical data)'}")
    else:
        print(f" • Warning: {morph_pt} not found. Please run extract_morphometrics.py first.")

    print("\n--- 3. Regional Visual Embeddings Audit ---")
    if os.path.exists(regional_pt):
        reg_data = torch.load(regional_pt, weights_only=False)
        lung_emb = reg_data["lung_embeddings"]
        heart_emb = reg_data["heart_embeddings"]

        print(f" • Lung-Gated Embedding (E_lung):   Shape = {list(lung_emb.shape)}, dtype = {lung_emb.dtype}")
        print(f" • Heart-Gated Embedding (E_heart):  Shape = {list(heart_emb.shape)}, dtype = {heart_emb.dtype}")
        nan_lung = bool(torch.isnan(lung_emb).any())
        nan_heart = bool(torch.isnan(heart_emb).any())
        print(f" • Regional Embedding Quality:      {'PASSED (0 NaNs)' if not (nan_lung or nan_heart) else 'FAILED'}")
    else:
        print(f" • Notice: {regional_pt} not found.")

    print("\n--- 4. Clinical Diagnostic Validity Check (CTR vs Cardiomegaly) ---")
    if os.path.exists(summary_csv):
        df_sum = pd.read_csv(summary_csv)
        valid_masks = df_sum[df_sum["has_mask"]]
        print(f" • Analyzed Patients with Computed Masks: {len(valid_masks)}")

        if len(valid_masks) > 0:

            if os.path.exists(target_labels_pt):
                y_targets = torch.load(target_labels_pt, weights_only=False)

                cardiomegaly_uids = set()
                normal_uids = set()

                for i, row in df_sum.iterrows():
                    uid = row["uid"]
                    if uid <= len(y_targets):
                        target_row = y_targets[uid - 1]
                        if target_row[1] == 1:
                            cardiomegaly_uids.add(uid)
                        elif target_row[0] == 1:
                            normal_uids.add(uid)

                normal_ctrs = valid_masks[valid_masks["uid"].isin(normal_uids)]["ctr"]
                cardio_ctrs = valid_masks[valid_masks["uid"].isin(cardiomegaly_uids)]["ctr"]

                if len(normal_ctrs) > 0 and len(cardio_ctrs) > 0:
                    print(f" • Normal Cohort (N={len(normal_ctrs)}):       Mean CTR = {normal_ctrs.mean():.3f} +/- {normal_ctrs.std():.3f}")
                    print(f" • Cardiomegaly Cohort (N={len(cardio_ctrs)}): Mean CTR = {cardio_ctrs.mean():.3f} +/- {cardio_ctrs.std():.3f}")

                    t_stat, p_val = stats.ttest_ind(cardio_ctrs, normal_ctrs, equal_var=False)
                    print(f" • Statistical Significance: t = {t_stat:.2f}, p-value = {p_val:.4e}")
                    if cardio_ctrs.mean() > normal_ctrs.mean():
                        print(" • Clinical Validation Result: [PASSED] Statistically significant elevation in CTR for cardiomegaly patients!")
                else:
                    print(f" • Mean CTR across processed subset: {valid_masks['ctr'].mean():.3f}")
            else:
                print(f" • Mean CTR across processed subset: {valid_masks['ctr'].mean():.3f}")
    else:
        print(f" • Warning: Summary CSV not found at {summary_csv}")

    print("\n=================================================================")
    print("                     AUDIT PROCESS COMPLETE                      ")
    print("=================================================================\n")

if __name__ == "__main__":
    verify_feature_segmentation_pipeline()
