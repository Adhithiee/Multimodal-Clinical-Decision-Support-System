import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

class Clinical1DCNN(nn.Module):
    """
    1D Convolutional Neural Network (CNN) Classifier for Fused Clinical Vectors.

    Architecture:
      Input: [Batch, 1, Feature_Dim] (e.g. 256-d fused vector)
      -> Conv1D Block 1: Conv1D (k=5) + BatchNorm + GELU + MaxPool1D
      -> Conv1D Block 2: Conv1D (k=3) + BatchNorm + GELU + MaxPool1D
      -> Conv1D Block 3: Conv1D (k=3) + BatchNorm + GELU + AdaptiveAvgPool1D
      -> Flatten: 128-d latent convolutional representation
      -> Dense Head: Dropout + Linear(128->64) + GELU + Linear(64->8)
      -> Output: 8 independent disease logits (Multi-label Sigmoid)
    """
    def __init__(self, in_features: int = 256, num_classes: int = 8, dropout: float = 0.3):
        super(Clinical1DCNN, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.pool1(F.gelu(self.bn1(self.conv1(x))))
        x = self.pool2(F.gelu(self.bn2(self.conv2(x))))
        x = self.global_pool(F.gelu(self.bn3(self.conv3(x))))

        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits

class FusedVectorDataset(Dataset):
    def __init__(self, uids, features, labels):
        self.uids = uids
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        return {
            "uid": self.uids[idx],
            "feature": self.features[idx],
            "label": self.labels[idx]
        }

def load_fused_data(base_dir: str, fusion_source: str = "fused"):
    """
    Loads fused vectors and matched target labels with anti-leakage train/val/test splits.
    Supports:
      - 'fused': 256-d fused latent embeddings from fused_features.pt
      - 'concat': Full concatenated multimodal vectors (Image + Text + Regional + Morphometrics)
    """
    features_dir = os.path.join(base_dir, "extracted_features")
    splits_file = os.path.join(features_dir, "dataset_splits.json")

    if not os.path.exists(splits_file):
        raise FileNotFoundError(f"Missing dataset splits at: {splits_file}")

    with open(splits_file, "r") as f:
        splits = json.load(f)

    if fusion_source == "fused":
        fused_file = os.path.join(features_dir, "fused_features.pt")
        if not os.path.exists(fused_file):
            raise FileNotFoundError(f"Missing fused_features.pt at: {fused_file}. Please run fuse_features.py first.")
        data = torch.load(fused_file, weights_only=False)
        uids = data["patient_uids"]
        features = data["fused_embeddings"]
        labels = data["target_labels"]
        target_classes = data.get("target_classes", [
            "Normal / No Finding", "Cardiomegaly", "Pleural Effusion",
            "Pulmonary Atelectasis", "Consolidation / Infiltrate / Pneumonia",
            "Pulmonary Edema", "Opacity / Granuloma / Nodule", "Degenerative / Thoracic Spine"
        ])
    else:
        img_data = torch.load(os.path.join(features_dir, "image_features.pt"), weights_only=False)
        txt_data = torch.load(os.path.join(features_dir, "text_features.pt"), weights_only=False)
        reg_data = torch.load(os.path.join(features_dir, "regional_features.pt"), weights_only=False)
        mor_data = torch.load(os.path.join(features_dir, "morphometric_features.pt"), weights_only=False)

        uids = img_data["uids"]
        features = torch.cat([
            img_data["image_embeddings"],
            txt_data["text_embeddings"],
            reg_data["lung_embeddings"],
            reg_data["heart_embeddings"],
            mor_data["features"]
        ], dim=-1)
        labels = img_data["labels"]
        target_classes = img_data.get("label_names", [
            "Normal / No Finding", "Cardiomegaly", "Pleural Effusion",
            "Pulmonary Atelectasis", "Consolidation / Infiltrate / Pneumonia",
            "Pulmonary Edema", "Opacity / Granuloma / Nodule", "Degenerative / Thoracic Spine"
        ])

    uid_list = [int(u) for u in uids]
    uid_to_idx = {uid: idx for idx, uid in enumerate(uid_list)}

    train_idx = [uid_to_idx[u] for u in splits["train_uids"] if u in uid_to_idx]
    val_idx   = [uid_to_idx[u] for u in splits["val_uids"] if u in uid_to_idx]
    test_idx  = [uid_to_idx[u] for u in splits["test_uids"] if u in uid_to_idx]

    train_set = FusedVectorDataset([uid_list[i] for i in train_idx], features[train_idx], labels[train_idx])
    val_set   = FusedVectorDataset([uid_list[i] for i in val_idx], features[val_idx], labels[val_idx])
    test_set  = FusedVectorDataset([uid_list[i] for i in test_idx], features[test_idx], labels[test_idx])

    return train_set, val_set, test_set, features.shape[-1], target_classes

def evaluate_model(model, data_loader, device, target_classes):
    model.eval()
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for batch in data_loader:
            x = batch["feature"].to(device)
            y = batch["label"].to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)

            all_targets.append(y.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_targets = np.vstack(all_targets)
    all_probs = np.vstack(all_probs)

    num_classes = len(target_classes)
    aurocs = []
    maps = []
    f1s = []
    sensitivities = []
    specificities = []
    class_results = []

    for c in range(num_classes):
        y_true = all_targets[:, c]
        y_score = all_probs[:, c]
        y_pred = (y_score >= 0.50).astype(int)

        if len(np.unique(y_true)) > 1:
            auc = roc_auc_score(y_true, y_score)
            ap = average_precision_score(y_true, y_score)
        else:
            auc = 0.5
            ap = 0.0

        f1 = f1_score(y_true, y_pred, zero_division=0)

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        aurocs.append(auc)
        maps.append(ap)
        f1s.append(f1)
        sensitivities.append(sens)
        specificities.append(spec)

        class_results.append({
            "class_name": target_classes[c],
            "auroc": float(auc),
            "ap": float(ap),
            "f1": float(f1),
            "sensitivity": float(sens),
            "specificity": float(spec),
            "positive_count": int(np.sum(y_true))
        })

    metrics = {
        "macro_auroc": float(np.mean(aurocs)),
        "macro_map": float(np.mean(maps)),
        "macro_f1": float(np.mean(f1s)),
        "mean_sensitivity": float(np.mean(sensitivities)),
        "mean_specificity": float(np.mean(specificities)),
        "per_class": class_results,
        "probabilities": all_probs,
        "targets": all_targets
    }
    return metrics

def run_1d_cnn_pipeline(args):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("=" * 70)
    print("      1D CNN CLASSIFIER FOR FUSED CLINICAL MULTIMODAL VECTORS     ")
    print("=" * 70)

    print(f"\n[Step 1/4] Loading Fused Clinical Vectors (Source: '{args.fusion_source}')...")
    train_set, val_set, test_set, in_features, target_classes = load_fused_data(base_dir, args.fusion_source)
    print(f" • Input Fused Vector Dimension: {in_features}")
    print(f" • Train Patients: {len(train_set)} | Val Patients: {len(val_set)} | Test Patients: {len(test_set)}")
    print(f" • Target Pathologies ({len(target_classes)}): {', '.join(target_classes[:4])}...")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"\n[Step 2/4] Initializing 1D Convolutional Neural Network on [{device}]...")
    model = Clinical1DCNN(in_features=in_features, num_classes=len(target_classes), dropout=args.dropout).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" • Model Architecture: 3x Conv1D Blocks + AdaptiveAvgPool1D + Classification Head")
    print(f" • Total Trainable Parameters: {total_params:,}")

    all_train_labels = train_set.labels
    pos_counts = all_train_labels.sum(dim=0)
    total_samples = len(train_set)
    pos_weights = (total_samples - pos_counts) / torch.clamp(pos_counts, min=1.0)
    pos_weights = torch.clamp(pos_weights, min=1.0, max=10.0).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    print(f"\n[Step 3/4] Training 1D CNN ({args.epochs} Epochs, Batch Size {args.batch_size})...")
    best_val_auc = 0.0
    best_model_path = os.path.join(base_dir, "extracted_features", "cnn1d_classifier.pth")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            x = batch["feature"].to(device)
            y = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * len(x)

        train_loss /= len(train_set)

        val_metrics = evaluate_model(model, val_loader, device, target_classes)
        val_auc = val_metrics["macro_auroc"]
        val_f1 = val_metrics["macro_f1"]
        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_auroc": best_val_auc,
                "in_features": in_features,
                "target_classes": target_classes
            }, best_model_path)

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f" Epoch [{epoch:02d}/{args.epochs:02d}] | Train Loss: {train_loss:.4f} | Val Macro-AUROC: {val_auc:.4f} | Val Macro-F1: {val_f1:.4f} | Best Val AUC: {best_val_auc:.4f}")

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.1f}s. Best checkpoint saved to: {best_model_path}")

    print(f"\n[Step 4/4] Evaluating Best 1D CNN Model on Unseen Clinical Test Partition (N={len(test_set)})...")
    checkpoint = torch.load(best_model_path, weights_only=False, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate_model(model, test_loader, device, target_classes)

    print("\n" + "=" * 78)
    print(f"{'Idx':<4} {'Target Pathology':<36} {'AUROC':<9} {'mAP':<8} {'F1':<8} {'Sens':<8} {'Spec':<8}")
    print("-" * 78)
    for i, c_res in enumerate(test_metrics["per_class"]):
        print(f"[{i}]  {c_res['class_name']:<36} {c_res['auroc']:<9.4f} {c_res['ap']:<8.4f} {c_res['f1']:<8.4f} {c_res['sensitivity']:<8.4f} {c_res['specificity']:<8.4f}")
    print("=" * 78)
    print(f"Overall Test Macro-AUROC : {test_metrics['macro_auroc']:.4f}")
    print(f"Overall Test Mean-mAP    : {test_metrics['macro_map']:.4f}")
    print(f"Overall Test Macro-F1    : {test_metrics['macro_f1']:.4f}")
    print(f"Overall Mean Sensitivity : {test_metrics['mean_sensitivity']:.4f}")
    print(f"Overall Mean Specificity : {test_metrics['mean_specificity']:.4f}")
    print("=" * 78)

    output_res = {
        "model": "Clinical 1D CNN Classifier",
        "fusion_source": args.fusion_source,
        "input_features": in_features,
        "test_macro_auroc": test_metrics["macro_auroc"],
        "test_macro_map": test_metrics["macro_map"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_mean_sensitivity": test_metrics["mean_sensitivity"],
        "test_mean_specificity": test_metrics["mean_specificity"],
        "per_class": test_metrics["per_class"]
    }

    res_path = os.path.join(base_dir, "extracted_features", "cnn1d_evaluation_results.json")
    with open(res_path, "w") as f:
        json.dump(output_res, f, indent=2)
    print(f"Audit results exported to: {res_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and Evaluate 1D CNN on Fused Multimodal Clinical Vectors.")
    parser.add_argument("--fusion-source", type=str, default="fused", choices=["fused", "concat"],
                        help="'fused' loads the 256-d fused vector; 'concat' concatenates all unimodal features.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--dropout", type=float, default=0.25, help="Dropout rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")

    args = parser.parse_args()
    run_1d_cnn_pipeline(args)

