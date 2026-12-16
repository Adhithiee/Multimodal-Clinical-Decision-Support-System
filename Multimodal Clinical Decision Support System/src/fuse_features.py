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

class MultimodalClinicalDataset(Dataset):
    """
    Unified Multimodal Clinical Dataset incorporating:
      - Global Chest Radiograph Embeddings (DenseNet-121): R^1024
      - Clinical Narrative Embeddings (Bio_ClinicalBERT):  R^768
      - Regional Lung-Gated Embeddings:                    R^512
      - Regional Heart-Gated Embeddings:                   R^512
      - Clinical Morphometric Biomarkers:                  R^8
      - Target Pathology Ground Truth:                     {0, 1}^8
    """
    def __init__(self, uids, text_emb, img_emb, lung_emb, heart_emb, morph_feat, targets):
        self.uids = uids
        self.text_emb = torch.as_tensor(text_emb, dtype=torch.float32)
        self.img_emb = torch.as_tensor(img_emb, dtype=torch.float32)
        self.lung_emb = torch.as_tensor(lung_emb, dtype=torch.float32)
        self.heart_emb = torch.as_tensor(heart_emb, dtype=torch.float32)
        self.morph_feat = torch.as_tensor(morph_feat, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        return {
            "uid": self.uids[idx],
            "text": self.text_emb[idx],
            "image": self.img_emb[idx],
            "lung": self.lung_emb[idx],
            "heart": self.heart_emb[idx],
            "morph": self.morph_feat[idx],
            "target": self.targets[idx]
        }

def standardize_morphometrics(train_morph, val_morph, test_morph, full_morph):
    """
    Standardizes continuous morphometric indicators (CTR, thoracic/cardiac diameters, areas).
    Statistics (mean and std) are calculated strictly on the training partition
    to eliminate any statistical data leakage into validation or testing sets.
    """
    train_mean = train_morph.mean(dim=0, keepdim=True)
    train_std = train_morph.std(dim=0, keepdim=True)
    train_std = torch.where(train_std < 1e-6, torch.ones_like(train_std), train_std)

    train_norm = (train_morph - train_mean) / train_std
    val_norm = (val_morph - train_mean) / train_std
    test_norm = (test_morph - train_mean) / train_std
    full_norm = (full_morph - train_mean) / train_std

    return train_norm, val_norm, test_norm, full_norm, train_mean, train_std

class ModalityProjector(nn.Module):
    """
    Projects arbitrary-dimensional unimodal representations into a standardized
    shared latent space of dimension d_embed, equipped with LayerNorm, GELU, and Dropout.
    """
    def __init__(self, in_dim: int, embed_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ConcatenationFusionModel(nn.Module):
    """
    Concatenates projected unimodal embeddings into a joint representation vector
    and processes via multi-layer perceptron with residual connection.
    """
    def __init__(self, embed_dim: int = 256, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.proj_text = ModalityProjector(768, embed_dim, dropout)
        self.proj_img = ModalityProjector(1024, embed_dim, dropout)
        self.proj_lung = ModalityProjector(512, embed_dim, dropout)
        self.proj_heart = ModalityProjector(512, embed_dim, dropout)
        self.proj_morph = ModalityProjector(8, embed_dim, dropout)

        total_dim = embed_dim * 5
        self.fusion_mlp = nn.Sequential(
            nn.Linear(total_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, text, img, lung, heart, morph):
        z_t = self.proj_text(text)
        z_i = self.proj_img(img)
        z_l = self.proj_lung(lung)
        z_h = self.proj_heart(heart)
        z_m = self.proj_morph(morph)

        concat = torch.cat([z_t, z_i, z_l, z_h, z_m], dim=-1)
        fused = self.fusion_mlp(concat)
        logits = self.classifier(fused)
        return logits, fused, None

class CrossModalAttentionModel(nn.Module):
    """
    Applies Multi-Head Cross-Attention where the clinical text queries visual/anatomical
    representations, grounding narrative assertions in radiographic regions.
    """
    def __init__(self, embed_dim: int = 256, num_heads: int = 4, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.proj_text = ModalityProjector(768, embed_dim, dropout)
        self.proj_img = ModalityProjector(1024, embed_dim, dropout)
        self.proj_lung = ModalityProjector(512, embed_dim, dropout)
        self.proj_heart = ModalityProjector(512, embed_dim, dropout)
        self.proj_morph = ModalityProjector(8, embed_dim, dropout)

        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, text, img, lung, heart, morph):
        z_t = self.proj_text(text).unsqueeze(1)
        z_i = self.proj_img(img).unsqueeze(1)
        z_l = self.proj_lung(lung).unsqueeze(1)
        z_h = self.proj_heart(heart).unsqueeze(1)
        z_m = self.proj_morph(morph).unsqueeze(1)

        visual_seq = torch.cat([z_i, z_l, z_h, z_m], dim=1)

        attn_out, attn_weights = self.cross_attn(query=z_t, key=visual_seq, value=visual_seq)
        x = self.norm1(z_t + attn_out)
        fused = self.norm2(x + self.ffn(x)).squeeze(1)

        logits = self.classifier(fused)
        return logits, fused, attn_weights.squeeze(1)

class MultimodalTransformerFusion(nn.Module):
    """
    Multimodal Transformer Fusion Network (Full Architecture)
    Treats each modality stream as a multimodal token in a sequence:
      Tokens = [Text_Note, Global_CXR, Lung_ROI, Heart_ROI, Morphometrics] in R^{B x 5 x D}
    Features:
      1. Learnable Modality Type Embeddings for modality distinction
      2. Multi-Head Bidirectional Self-Attention Transformer Layers
      3. Dynamic Modality-Importance Attention Scoring for clinical explainability
      4. Learned Context Pooling to produce unified fused embedding E_fused in R^{B x D}
      5. Multi-label diagnostic classification head for 8 thoracic conditions
    """
    def __init__(self, embed_dim: int = 256, num_heads: int = 4, num_layers: int = 2,
                 num_classes: int = 8, dropout: float = 0.15):
        super().__init__()
        self.embed_dim = embed_dim

        self.proj_text = ModalityProjector(768, embed_dim, dropout)
        self.proj_img = ModalityProjector(1024, embed_dim, dropout)
        self.proj_lung = ModalityProjector(512, embed_dim, dropout)
        self.proj_heart = ModalityProjector(512, embed_dim, dropout)
        self.proj_morph = ModalityProjector(8, embed_dim, dropout)

        self.modality_ids = nn.Parameter(torch.randn(1, 5, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.modality_attention = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )

    def forward(self, text, img, lung, heart, morph):
        z_t = self.proj_text(text).unsqueeze(1)
        z_i = self.proj_img(img).unsqueeze(1)
        z_l = self.proj_lung(lung).unsqueeze(1)
        z_h = self.proj_heart(heart).unsqueeze(1)
        z_m = self.proj_morph(morph).unsqueeze(1)

        seq = torch.cat([z_t, z_i, z_l, z_h, z_m], dim=1) + self.modality_ids

        encoded = self.transformer(seq)

        attn_scores = self.modality_attention(encoded)
        attn_weights = F.softmax(attn_scores, dim=1)

        fused = torch.sum(encoded * attn_weights, dim=1)
        fused = self.norm(fused)

        logits = self.classifier(fused)
        return logits, fused, attn_weights.squeeze(-1)

class UnimodalTextModel(nn.Module):
    """Text-only baseline using Bio_ClinicalBERT embeddings."""
    def __init__(self, embed_dim: int = 256, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.proj = ModalityProjector(768, embed_dim, dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, text, *args):
        z = self.proj(text)
        logits = self.classifier(z)
        return logits, z, None

class UnimodalImageModel(nn.Module):
    """Vision-only baseline using Global CXR + Regional Lung + Heart + Morphometrics."""
    def __init__(self, embed_dim: int = 256, num_classes: int = 8, dropout: float = 0.2):
        super().__init__()
        self.proj_img = ModalityProjector(1024, embed_dim, dropout)
        self.proj_lung = ModalityProjector(512, embed_dim, dropout)
        self.proj_heart = ModalityProjector(512, embed_dim, dropout)
        self.proj_morph = ModalityProjector(8, embed_dim, dropout)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, text, img, lung, heart, morph):
        z_i = self.proj_img(img)
        z_l = self.proj_lung(lung)
        z_h = self.proj_heart(heart)
        z_m = self.proj_morph(morph)

        fused = self.mlp(torch.cat([z_i, z_l, z_h, z_m], dim=-1))
        logits = self.classifier(fused)
        return logits, fused, None

def evaluate_model_performance(y_true: np.ndarray, y_prob: np.ndarray, class_names: list, threshold: float = 0.5):
    """
    Computes comprehensive clinical evaluation metrics:
      - Macro & Micro AUROC
      - Mean Average Precision (mAP / PR-AUC)
      - Macro & Micro F1-score
      - Sensitivity / Recall
      - Specificity
    """
    y_pred = (y_prob >= threshold).astype(int)
    num_classes = y_true.shape[1]

    class_metrics = []
    roc_list = []
    ap_list = []

    for i in range(num_classes):
        c_true = y_true[:, i]
        c_prob = y_prob[:, i]
        c_pred = y_pred[:, i]

        if len(np.unique(c_true)) > 1:
            auc = roc_auc_score(c_true, c_prob)
            ap = average_precision_score(c_true, c_prob)
            roc_list.append(auc)
            ap_list.append(ap)
        else:
            auc = np.nan
            ap = np.nan

        f1 = f1_score(c_true, c_pred, zero_division=0)
        rec = recall_score(c_true, c_pred, zero_division=0)
        tn = np.sum((c_true == 0) & (c_pred == 0))
        fp = np.sum((c_true == 0) & (c_pred == 1))
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        class_metrics.append({
            "pathology": class_names[i],
            "auroc": float(auc),
            "mAP": float(ap),
            "f1_score": float(f1),
            "sensitivity": float(rec),
            "specificity": float(spec),
            "support": int(c_true.sum())
        })

    macro_auc = float(np.nanmean(roc_list))
    mAP = float(np.nanmean(ap_list))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_sens = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "macro_auroc": macro_auc,
        "mAP": mAP,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "macro_sensitivity": macro_sens,
        "per_class": class_metrics
    }

def train_and_evaluate_model(model, train_loader, val_loader, test_loader,
                             pos_weight, class_names, epochs=35, lr=2e-4, weight_decay=1e-4, device="cpu"):
    """
    Trains a model with early stopping on validation loss, Cosine Annealing learning rate schedule,
    and weighted binary cross-entropy loss to handle clinical class imbalance.
    """
    model.to(device)
    pos_weight = pos_weight.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            targets = batch["target"].to(device)
            optimizer.zero_grad()

            logits, _, _ = model(
                batch["text"].to(device),
                batch["image"].to(device),
                batch["lung"].to(device),
                batch["heart"].to(device),
                batch["morph"].to(device)
            )

            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(targets)

        train_loss /= len(train_loader.dataset)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                targets = batch["target"].to(device)
                logits, _, _ = model(
                    batch["text"].to(device),
                    batch["image"].to(device),
                    batch["lung"].to(device),
                    batch["heart"].to(device),
                    batch["morph"].to(device)
                )
                loss = criterion(logits, targets)
                val_loss += loss.item() * len(targets)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    model.eval()
    test_probs = []
    test_targets = []
    test_fused = []
    test_attn = []

    with torch.no_grad():
        for batch in test_loader:
            targets = batch["target"].to(device)
            logits, fused, attn = model(
                batch["text"].to(device),
                batch["image"].to(device),
                batch["lung"].to(device),
                batch["heart"].to(device),
                batch["morph"].to(device)
            )
            probs = torch.sigmoid(logits).cpu().numpy()
            test_probs.append(probs)
            test_targets.append(targets.cpu().numpy())
            test_fused.append(fused.cpu().numpy())
            if attn is not None:
                test_attn.append(attn.cpu().numpy())

    test_probs = np.concatenate(test_probs, axis=0)
    test_targets = np.concatenate(test_targets, axis=0)
    test_metrics = evaluate_model_performance(test_targets, test_probs, class_names)

    return model, best_val_loss, test_metrics, test_probs, test_targets

def run_feature_fusion_pipeline(epochs=30, batch_size=64):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    features_dir = os.path.join(base_dir, "extracted_features")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    print("=================================================================")
    print("      MULTIMODAL FEATURE FUSION & CLINICAL INTEGRATION PIPELINE  ")
    print("=================================================================")

    print("\n[Step 1/5] Loading extracted multimodal feature tensors...")
    uids = torch.load(os.path.join(features_dir, "patient_uids.pt"), weights_only=False)
    img_data = torch.load(os.path.join(features_dir, "image_features.pt"), weights_only=False)
    text_data = torch.load(os.path.join(features_dir, "text_features.pt"), weights_only=False)
    reg_data = torch.load(os.path.join(features_dir, "regional_features.pt"), weights_only=False)
    morph_data = torch.load(os.path.join(features_dir, "morphometric_features.pt"), weights_only=False)
    target_labels = torch.load(os.path.join(features_dir, "target_labels.pt"), weights_only=False)

    with open(os.path.join(features_dir, "dataset_splits.json"), "r") as f:
        splits = json.load(f)

    train_idx = splits["train_indices"]
    val_idx = splits["val_indices"]
    test_idx = splits["test_indices"]
    class_names = text_data.get("target_classes", [
        "Normal / No Finding", "Cardiomegaly", "Pleural Effusion", "Pulmonary Atelectasis",
        "Consolidation / Infiltrate / Pneumonia", "Pulmonary Edema",
        "Opacity / Granuloma / Nodule", "Degenerative / Thoracic Spine"
    ])

    print(f"  â€¢ Total Patient Cohort:       {len(uids)} cases")
    print(f"  â€¢ Train Split:                {len(train_idx)} cases (80%)")
    print(f"  â€¢ Validation Split:           {len(val_idx)} cases (10%)")
    print(f"  â€¢ Held-Out Test Split:        {len(test_idx)} cases (10%)")
    print(f"  â€¢ Target Pathologies:         {len(class_names)} clinical categories")

    img_emb = img_data["image_embeddings"]
    text_emb = text_data["text_embeddings"]
    lung_emb = reg_data["lung_embeddings"]
    heart_emb = reg_data["heart_embeddings"]
    morph_feat = morph_data["features"]

    print("\n[Step 2/5] Standardizing clinical morphometric biomarkers (zero-leakage)...")
    train_morph, val_morph, test_morph, full_morph, morph_mean, morph_std = standardize_morphometrics(
        morph_feat[train_idx], morph_feat[val_idx], morph_feat[test_idx], morph_feat
    )

    train_targets = target_labels[train_idx].float()
    pos_counts = train_targets.sum(dim=0)
    neg_counts = len(train_idx) - pos_counts
    pos_weights = neg_counts / torch.clamp(pos_counts, min=1.0)
    print(f"  â€¢ Computed Class Weights (Imbalance Compensation): {[round(x, 2) for x in pos_weights.tolist()]}")

    train_dataset = MultimodalClinicalDataset(
        [uids[i] for i in train_idx], text_emb[train_idx], img_emb[train_idx],
        lung_emb[train_idx], heart_emb[train_idx], train_morph, target_labels[train_idx]
    )
    val_dataset = MultimodalClinicalDataset(
        [uids[i] for i in val_idx], text_emb[val_idx], img_emb[val_idx],
        lung_emb[val_idx], heart_emb[val_idx], val_morph, target_labels[val_idx]
    )
    test_dataset = MultimodalClinicalDataset(
        [uids[i] for i in test_idx], text_emb[test_idx], img_emb[test_idx],
        lung_emb[test_idx], heart_emb[test_idx], test_morph, target_labels[test_idx]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    full_dataset = MultimodalClinicalDataset(
        uids, text_emb, img_emb, lung_emb, heart_emb, full_norm:=full_morph, target_labels
    )
    full_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False)

    print("\n[Step 3/5] Benchmarking Multimodal Fusion Architectures vs. Baselines...")
    models_to_benchmark = {
        "Unimodal Text (Bio_ClinicalBERT)": UnimodalTextModel(embed_dim=256, num_classes=8),
        "Unimodal Image (DenseNet + Regional)": UnimodalImageModel(embed_dim=256, num_classes=8),
        "Early Concatenation Fusion": ConcatenationFusionModel(embed_dim=256, num_classes=8),
        "Cross-Modal Attention (CMA)": CrossModalAttentionModel(embed_dim=256, num_classes=8),
        "Multimodal Transformer Fusion (Proposed)": MultimodalTransformerFusion(
            embed_dim=256, num_heads=4, num_layers=2, num_classes=8
        )
    }

    benchmark_results = {}
    trained_models = {}

    for name, model_arch in models_to_benchmark.items():
        print(f"\n  âž¡ Training [{name}] for {epochs} epochs...")
        start_t = time.time()
        trained_m, best_v_loss, metrics, probs, targets = train_and_evaluate_model(
            model_arch, train_loader, val_loader, test_loader,
            pos_weight=pos_weights, class_names=class_names, epochs=epochs
        )
        elapsed = time.time() - start_t
        trained_models[name] = trained_m
        benchmark_results[name] = {
            "val_loss": round(float(best_v_loss), 4),
            "test_macro_auroc": round(metrics["macro_auroc"], 4),
            "test_mAP": round(metrics["mAP"], 4),
            "test_macro_f1": round(metrics["macro_f1"], 4),
            "test_micro_f1": round(metrics["micro_f1"], 4),
            "test_sensitivity": round(metrics["macro_sensitivity"], 4),
            "training_time_sec": round(elapsed, 1),
            "per_class": metrics["per_class"]
        }
        print(f"     Val Loss: {best_v_loss:.4f} | Test AUROC: {metrics['macro_auroc']:.4f} | "
              f"mAP: {metrics['mAP']:.4f} | Macro F1: {metrics['macro_f1']:.4f} ({elapsed:.1f}s)")

    print("\n=================================================================")
    print("             MULTIMODAL FUSION ARCHITECTURE BENCHMARK            ")
    print("=================================================================")
    table_data = []
    for k, v in benchmark_results.items():
        table_data.append({
            "Architecture": k,
            "AUROC": f"{v['test_macro_auroc']:.4f}",
            "mAP (PR-AUC)": f"{v['test_mAP']:.4f}",
            "Macro F1": f"{v['test_macro_f1']:.4f}",
            "Micro F1": f"{v['test_micro_f1']:.4f}",
            "Sensitivity": f"{v['test_sensitivity']:.4f}",
            "Time (s)": f"{v['training_time_sec']:.1f}"
        })
    df_table = pd.DataFrame(table_data)
    print(df_table.to_string(index=False))

    benchmark_json_path = os.path.join(features_dir, "fusion_benchmark_results.json")
    with open(benchmark_json_path, "w") as f:
        json.dump(benchmark_results, f, indent=2)
    print(f"\n  â€¢ Benchmark Summary saved to: {benchmark_json_path}")

    print("\n[Step 4/5] Generating Unified Multimodal Feature Embeddings for All 3,851 Patients...")
    best_model = trained_models["Multimodal Transformer Fusion (Proposed)"]
    best_model.eval()

    all_fused_embs = []
    all_modality_weights = []
    all_logits = []
    all_probs = []

    with torch.no_grad():
        for batch in full_loader:
            logits, fused, weights = best_model(
                batch["text"], batch["image"], batch["lung"], batch["heart"], batch["morph"]
            )
            all_fused_embs.append(fused.cpu())
            all_modality_weights.append(weights.cpu())
            all_logits.append(logits.cpu())
            all_probs.append(torch.sigmoid(logits).cpu())

    all_fused_embs = torch.cat(all_fused_embs, dim=0)
    all_modality_weights = torch.cat(all_modality_weights, dim=0)
    all_logits = torch.cat(all_logits, dim=0)
    all_probs = torch.cat(all_probs, dim=0)

    fused_features_path = os.path.join(features_dir, "fused_features.pt")
    torch.save({
        "patient_uids": uids,
        "fused_embeddings": all_fused_embs,
        "modality_importance_weights": all_modality_weights,
        "modality_token_names": ["Text_Narrative", "Global_CXR", "Lung_ROI", "Heart_ROI", "Morphometrics"],
        "predicted_logits": all_logits,
        "predicted_probabilities": all_probs,
        "target_labels": target_labels,
        "target_classes": class_names,
        "embedding_dim": all_fused_embs.shape[1],
        "test_performance": benchmark_results["Multimodal Transformer Fusion (Proposed)"]
    }, fused_features_path)
    print(f"  â€¢ Unified Fused Feature Tensor saved to: {fused_features_path} ({all_fused_embs.shape})")

    model_checkpoint_path = os.path.join(models_dir, "multimodal_fusion_transformer.pt")
    torch.save({
        "model_state_dict": best_model.state_dict(),
        "embed_dim": 256,
        "num_heads": 4,
        "num_layers": 2,
        "num_classes": 8,
        "class_names": class_names,
        "morph_mean": morph_mean,
        "morph_std": morph_std,
        "metrics": benchmark_results["Multimodal Transformer Fusion (Proposed)"]
    }, model_checkpoint_path)
    print(f"  â€¢ Best Trained Fusion Model Checkpoint saved to: {model_checkpoint_path}")

    print("\n[Step 5/5] Generating Multimodal Decision Attribution Report...")
    attribution_rows = []
    modality_cols = ["weight_text", "weight_global_cxr", "weight_lung_roi", "weight_heart_roi", "weight_morphometrics"]

    for i in range(len(uids)):
        row = {
            "uid": int(uids[i]),
            "weight_text": round(float(all_modality_weights[i, 0]), 4),
            "weight_global_cxr": round(float(all_modality_weights[i, 1]), 4),
            "weight_lung_roi": round(float(all_modality_weights[i, 2]), 4),
            "weight_heart_roi": round(float(all_modality_weights[i, 3]), 4),
            "weight_morphometrics": round(float(all_modality_weights[i, 4]), 4),
        }
        top_idx = int(torch.argmax(all_probs[i]))
        row["primary_suspected_condition"] = class_names[top_idx]
        row["confidence"] = round(float(all_probs[i, top_idx]), 4)
        attribution_rows.append(row)

    df_attr = pd.DataFrame(attribution_rows)
    attr_csv_path = os.path.join(features_dir, "multimodal_attribution_summary.csv")
    df_attr.to_csv(attr_csv_path, index=False)
    print(f"  â€¢ Interpretability Attribution Summary saved to: {attr_csv_path}")

    print("\n=================================================================")
    print("      MULTIMODAL FEATURE FUSION PIPELINE COMPLETED SUCCESSFULLY  ")
    print("=================================================================\n")
    return benchmark_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal Feature Fusion Training & Evaluation")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs per architecture")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    args = parser.parse_args()

    run_feature_fusion_pipeline(epochs=args.epochs, batch_size=args.batch_size)

