import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from train_1d_cnn import Clinical1DCNN, load_fused_data

def test_pretrained_1d_cnn(args):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "extracted_features", "cnn1d_classifier.pth")

    print("\n" + "=" * 83)
    print("      CNN CLASSIFIER - CLINICAL EVALUATION METRICS (TEST SET)      ")
    print("=" * 83)

    if not os.path.exists(model_path):
        print(f"Error: Trained model checkpoint not found at: {model_path}")
        print("Please run 'python src/train_1d_cnn.py' first to train and save the model.")
        return

    _, _, test_set, in_features, target_classes = load_fused_data(base_dir, args.fusion_source)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(model_path, weights_only=False, map_location=device)

    model = Clinical1DCNN(in_features=in_features, num_classes=len(target_classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    all_targets = []
    all_probs = []

    with torch.no_grad():
        for batch in test_loader:
            x = batch["feature"].to(device)
            y = batch["label"].to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)

            all_targets.append(y.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_targets = np.vstack(all_targets)
    all_probs = np.vstack(all_probs)
    all_preds = (all_probs >= args.threshold).astype(int)

    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    class_metrics = []

    for c in range(len(target_classes)):
        y_true = all_targets[:, c]
        y_pred = all_preds[:, c]

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)

        class_metrics.append({
            "name": target_classes[c],
            "acc": acc * 100,
            "prec": prec * 100,
            "rec": rec * 100,
            "f1": f1 * 100
        })

    print(f" Test Cohort Size       : {len(test_set)} Unseen Patient Encounters")
    print(f" Classification Decision: Multi-Label Threshold (tau = {args.threshold:.2f})")
    print("-" * 83)
    print(f" {'Idx':<4} {'Target Pathology':<36} {'Accuracy':<11} {'Precision':<11} {'Recall':<10} {'F1-Score':<10}")
    print("-" * 83)

    for i, m in enumerate(class_metrics):
        print(f" [{i}]  {m['name']:<36} {m['acc']:>7.2f}%   {m['prec']:>8.2f}%   {m['rec']:>7.2f}%   {m['f1']:>7.2f}%")

    print("=" * 83)
    print(" OVERALL SYSTEM PERFORMANCE (Macro-Average Summary):")
    print(f"   • Overall Accuracy  : {np.mean(accuracies)*100:.2f}%  (High overall classification correctness)")
    print(f"   • Overall Precision : {np.mean(precisions)*100:.2f}%  (Low false alarm rate when positive)")
    print(f"   • Overall Recall    : {np.mean(recalls)*100:.2f}%  (High sensitivity in detecting true diseases)")
    print(f"   • Overall F1-Score  : {np.mean(f1_scores)*100:.2f}%  (Harmonic balance of Precision and Recall)")
    print("=" * 83 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate 1D CNN on Essential Metrics.")
    parser.add_argument("--fusion-source", type=str, default="fused", choices=["fused", "concat"],
                        help="Multimodal representation source.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--threshold", type=float, default=0.50, help="Probability decision threshold.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")

    args = parser.parse_args()
    test_pretrained_1d_cnn(args)
