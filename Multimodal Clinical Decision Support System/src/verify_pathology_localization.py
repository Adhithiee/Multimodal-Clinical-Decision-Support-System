import os
import torch
import numpy as np
import pandas as pd

def verify_pathology_localization_pipeline():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    features_dir = os.path.join(base_dir, "extracted_features")
    vis_dir = os.path.join(base_dir, "images", "pathology_visualizations")
    summary_csv = os.path.join(features_dir, "pathology_localizations.csv")
    lesion_pt = os.path.join(features_dir, "lesion_features.pt")
    target_labels_pt = os.path.join(features_dir, "target_labels.pt")

    print("=================================================================")
    print("      PATHOLOGY LOCALIZATION & ISOLATION PIPELINE AUDIT          ")
    print("=================================================================")

    print("\n--- 1. Pathology Visualization Previews Audit ---")
    if os.path.exists(vis_dir):
        vis_files = [f for f in os.listdir(vis_dir) if f.endswith("_localized.png")]
        print(f" • Localized Overlay Previews Found: {len(vis_files)} images in {vis_dir}")
        if len(vis_files) > 0:
            print(f"   Sample previews: {vis_files[:3]}")
    else:
        print(f" • Notice: Visualization directory not yet created at {vis_dir}")

    print("\n--- 2. Tabular Pathology Isolation Summary Audit ---")
    if os.path.exists(summary_csv):
        df_sum = pd.read_csv(summary_csv)
        total_cases = len(df_sum)
        cases_with_lesions = df_sum[df_sum["has_lesion"]]
        print(f" • Total Evaluated Cases: {total_cases}")
        print(f" • Cases with Detected Isolated Pathologies: {len(cases_with_lesions)} ({len(cases_with_lesions)/total_cases*100:.1f}%)")

        print("\n • Breakdown by Clinical Condition:")
        breakdown = df_sum.groupby("suspected_condition").agg(
            total_cases=("uid", "count"),
            detected_lesions=("has_lesion", "sum"),
            avg_involvement_pct=("organ_involvement_pct", "mean")
        ).reset_index()
        print(breakdown.to_string(index=False))

        print("\n • Breakdown by Laterality Distribution:")
        lat_dist = cases_with_lesions["laterality"].value_counts().reset_index()
        lat_dist.columns = ["Laterality", "Count"]
        print(lat_dist.to_string(index=False))
    else:
        print(f" • Notice: Summary CSV not found at {summary_csv}")

    print("\n--- 3. Quantitative Lesion Features Tensor Audit ---")
    if os.path.exists(lesion_pt):
        data = torch.load(lesion_pt, weights_only=False)
        tensor = data["lesion_features"]
        names = data["feature_names"]
        uids = data["uids"]

        print(f" • Feature Tensor Shape: {list(tensor.shape)} (Cases x Biomarkers)")
        print(f" • Extracted Lesion Indicators ({len(names)}):")
        for idx, name in enumerate(names):
            vals = tensor[:, idx].numpy()
            print(f"    [{idx}] {name:<25}: Mean = {vals.mean():.2f}, Min = {vals.min():.2f}, Max = {vals.max():.2f}")

        has_nan = bool(torch.isnan(tensor).any())
        print(f" • Numerical Sanity Check: {'FAILED (Contains NaNs)' if has_nan else 'PASSED (0 NaNs, clean numerical data)'}")
    else:
        print(f" • Notice: {lesion_pt} not found. Run isolate_pathology.py first.")

    print("\n=================================================================")
    print("                     AUDIT COMPLETE                              ")
    print("=================================================================")

if __name__ == "__main__":
    verify_pathology_localization_pipeline()
