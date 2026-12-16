import os
import re
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

TARGET_CLASSES = [
    "Normal / No Finding",
    "Cardiomegaly",
    "Pleural Effusion",
    "Pulmonary Atelectasis",
    "Consolidation / Infiltrate / Pneumonia",
    "Pulmonary Edema",
    "Opacity / Granuloma / Nodule",
    "Degenerative / Thoracic Spine"
]

PATTERNS = {
    0: r"\bnormal\b|\bno acute\b|\bno active\b",
    1: r"\bcardiomegaly\b|\benlarged heart\b|\bcardiac shadow\b|\bcardiac enlargement\b",
    2: r"\beffusion\b|\bblunting\b|\bpleural fluid\b",
    3: r"\batelectasis\b|\bcollapse\b|\bhypoinflation\b",
    4: r"\bconsolidation\b|\binfiltrate\b|\bpneumonia\b|\bairspace disease\b|\bair space\b",
    5: r"\bedema\b|\bvascular congestion\b|\bpulmonary congestion\b",
    6: r"\bopacity\b|\bopacities\b|\bgranuloma\b|\bcalcinosis\b|\bnodule\b|\bcicatrix\b",
    7: r"\bthoracic vertebrae\b|\bspondylosis\b|\bosteophyte\b|\bscoliosis\b|\bkyphosis\b|\bdegenerative\b|\barthr"
}

def extract_target_vector(mesh_val, problems_val):
    text = f"{str(mesh_val).lower()} {str(problems_val).lower()}"
    labels = np.zeros(8, dtype=np.int64)

    for idx, pattern in PATTERNS.items():
        if re.search(pattern, text):
            labels[idx] = 1

    if np.sum(labels[1:]) > 0 and labels[0] == 1:
        labels[0] = 0

    return labels

def format_clinical_sequence(indication, findings, impression):
    ind_str = str(indication).strip() if pd.notna(indication) and str(indication).strip() else "None reported"
    find_str = str(findings).strip() if pd.notna(findings) and str(findings).strip() else "None reported"
    imp_str = str(impression).strip() if pd.notna(impression) and str(impression).strip() else "None reported"

    return f"[CLS] Indication: {ind_str} [SEP] Findings: {find_str} [SEP] Impression: {imp_str} [SEP]"

def run_text_feature_extraction(
    model_name="emilyalsentzer/Bio_ClinicalBERT",
    batch_size=32,
    max_length=256
):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_csv = os.path.join(base_dir, "processed_dataset.csv")
    output_dir = os.path.join(base_dir, "extracted_features")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading dataset from: {dataset_csv}")
    df = pd.read_csv(dataset_csv)
    total_samples = len(df)
    print(f"Total patient encounters to process: {total_samples}")

    print(f"\nInitializing Clinical Language Model: {model_name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extraction Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    sequences = []
    uids = []
    target_labels = []

    print("\nFormatting clinical report text sequences and extracting target labels...")
    for _, row in df.iterrows():
        uid = int(row['uid'])
        seq = format_clinical_sequence(row.get('indication', ''), row.get('findings', ''), row.get('impression', ''))
        label_vec = extract_target_vector(row.get('mesh', ''), row.get('problems', ''))

        uids.append(uid)
        sequences.append(seq)
        target_labels.append(label_vec)

    target_labels_tensor = torch.tensor(np.array(target_labels), dtype=torch.long)
    patient_uids_tensor = torch.tensor(uids, dtype=torch.long)

    all_cls_embeddings = []
    all_mean_embeddings = []

    print(f"\nExtracting textual embeddings (Batch size: {batch_size}, Max length: {max_length})...")
    num_batches = int(np.ceil(total_samples / batch_size))

    with torch.no_grad():
        for b in tqdm(range(num_batches), desc="Processing Clinical Reports"):
            start_idx = b * batch_size
            end_idx = min((b + 1) * batch_size, total_samples)
            batch_texts = sequences[start_idx:end_idx]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )

            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state

            cls_repr = last_hidden[:, 0, :].cpu()
            all_cls_embeddings.append(cls_repr)

            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_hidden = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            mean_repr = (sum_hidden / sum_mask).cpu()
            all_mean_embeddings.append(mean_repr)

    text_cls_tensor = torch.cat(all_cls_embeddings, dim=0).float()
    text_mean_tensor = torch.cat(all_mean_embeddings, dim=0).float()

    print(f"\nSuccessfully extracted textual representations:")
    print(f" - [CLS] Text Embeddings Shape: {text_cls_tensor.shape}")
    print(f" - Mean-Pooled Embeddings Shape: {text_mean_tensor.shape}")
    print(f" - Target Labels Tensor Shape: {target_labels_tensor.shape}")
    print(f" - Patient UIDs Tensor Shape: {patient_uids_tensor.shape}")

    print("\nGenerating Anti-Leakage Patient-Level Splits (80% Train, 10% Val, 10% Test)...")
    np.random.seed(42)
    shuffled_indices = np.random.permutation(total_samples)

    n_train = int(0.80 * total_samples)
    n_val = int(0.10 * total_samples)

    train_idx = shuffled_indices[:n_train].tolist()
    val_idx = shuffled_indices[n_train:n_train + n_val].tolist()
    test_idx = shuffled_indices[n_train + n_val:].tolist()

    splits = {
        "train_uids": [int(uids[i]) for i in train_idx],
        "val_uids": [int(uids[i]) for i in val_idx],
        "test_uids": [int(uids[i]) for i in test_idx],
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "counts": {
            "total": total_samples,
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx)
        }
    }

    text_features_path = os.path.join(output_dir, "text_features.pt")
    target_labels_path = os.path.join(output_dir, "target_labels.pt")
    patient_uids_path = os.path.join(output_dir, "patient_uids.pt")
    splits_path = os.path.join(output_dir, "dataset_splits.json")

    torch.save({
        "text_embeddings": text_cls_tensor,
        "mean_pooled_embeddings": text_mean_tensor,
        "target_labels": target_labels_tensor,
        "patient_uids": patient_uids_tensor,
        "target_classes": TARGET_CLASSES
    }, text_features_path)

    torch.save(target_labels_tensor, target_labels_path)
    torch.save(patient_uids_tensor, patient_uids_path)

    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=4)

    print("\n--- Saved Artifacts to Disk ---")
    print(f" • Text Features & Embeddings: {text_features_path}")
    print(f" • Target Labels:              {target_labels_path}")
    print(f" • Patient UIDs:                {patient_uids_path}")
    print(f" • Patient Split JSON:          {splits_path}")

    print("\n--- Target Pathology Class Distribution Summary ---")
    pos_counts = target_labels_tensor.sum(dim=0).numpy()
    prevalences = (pos_counts / total_samples) * 100

    summary_df = pd.DataFrame({
        "Index": range(8),
        "Class Name": TARGET_CLASSES,
        "Positive Cases": pos_counts,
        "Prevalence (%)": np.round(prevalences, 2)
    })
    print(summary_df.to_string(index=False))

    all_zeros_count = int((target_labels_tensor.sum(dim=1) == 0).sum().item())
    print(f"\nUnassigned / Out-of-Top-8 Cases (All Zeros): {all_zeros_count} ({all_zeros_count / total_samples * 100:.2f}%)")
    print("Clinical report feature extraction completed successfully!")

if __name__ == "__main__":
    run_text_feature_extraction()
