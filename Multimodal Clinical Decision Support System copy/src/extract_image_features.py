import os
import cv2
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
import torchvision.models as models
import torchvision.transforms as transforms

class DenseNet121FeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super(DenseNet121FeatureExtractor, self).__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        densenet = models.densenet121(weights=weights)
        self.features = densenet.features
        self.relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.view_projector = nn.Linear(2048, 1024)

    def forward_single_image(self, x):
        features = self.features(x)
        out = self.relu(features)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return out, features

    def forward(self, frontal_img, lateral_img, has_lateral):
        frontal_vec, frontal_spatial = self.forward_single_image(frontal_img)

        batch_size = frontal_img.size(0)
        lateral_vec = torch.zeros_like(frontal_vec)

        if has_lateral.any():
            lateral_indices = torch.where(has_lateral)[0]
            lat_out, _ = self.forward_single_image(lateral_img[lateral_indices])
            lateral_vec[lateral_indices] = lat_out

        combined = torch.cat([frontal_vec, lateral_vec], dim=1)
        projected = self.view_projector(combined)
        return projected, frontal_vec, lateral_vec

def extract_labels_from_text(mesh_text, problems_text):
    text = f"{str(mesh_text).lower()} {str(problems_text).lower()}"
    labels = np.zeros(8, dtype=np.int64)

    if "normal" in text or "no acute abnormality" in text:
        labels[0] = 1
    if "cardiomegaly" in text or "enlarged heart" in text or "cardiac shadow" in text:
        labels[1] = 1
    if "effusion" in text or "blunting" in text:
        labels[2] = 1
    if "atelectasis" in text or "collapse" in text or "hypoinflation" in text:
        labels[3] = 1
    if "consolidation" in text or "infiltrate" in text or "pneumonia" in text:
        labels[4] = 1
    if "edema" in text or "congestion" in text:
        labels[5] = 1
    if "opacity" in text or "granuloma" in text or "nodule" in text or "calcinosis" in text:
        labels[6] = 1
    if "thoracic vertebrae" in text or "scoliosis" in text or "spondylosis" in text or "osteophyte" in text:
        labels[7] = 1

    return labels

def load_and_transform_image(img_rel_path, base_dir, transform):
    if not img_rel_path or pd.isna(img_rel_path):
        return None

    parts = img_rel_path.replace("\\", "/").split("/")
    filename = parts[-1]

    candidate_paths = [
        os.path.join(base_dir, "images", "images_processed", filename),
        os.path.join(base_dir, "images", "processed", filename),
        os.path.join(base_dir, img_rel_path.replace("/", os.sep).replace("\\", os.sep))
    ]

    actual_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            actual_path = p
            break

    if actual_path is None:
        return None

    img = cv2.imread(actual_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img_rgb = img_rgb.astype(np.float32) / 255.0
    tensor = transform(img_rgb)
    return tensor

def run_image_feature_extraction():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_csv = os.path.join(base_dir, "processed_dataset.csv")
    output_dir = os.path.join(base_dir, "extracted_features")
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(dataset_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DenseNet121FeatureExtractor(pretrained=True)
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    all_uids = []
    all_frontal_vecs = []
    all_lateral_vecs = []
    all_projected_vecs = []
    all_has_frontal = []
    all_has_lateral = []
    all_labels = []

    label_names = [
        "Normal",
        "Cardiomegaly",
        "Pleural Effusion",
        "Pulmonary Atelectasis",
        "Consolidation_Infiltrate",
        "Pulmonary Edema",
        "Opacity_Granuloma",
        "Degenerative_Bone"
    ]

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Image Features"):
            uid = int(row['uid'])
            frontal_entry = str(row['frontal_images']) if pd.notna(row['frontal_images']) else ""
            lateral_entry = str(row['lateral_images']) if pd.notna(row['lateral_images']) else ""

            frontal_file = frontal_entry.split(";")[0] if frontal_entry else ""
            lateral_file = lateral_entry.split(";")[0] if lateral_entry else ""

            frontal_tensor = load_and_transform_image(frontal_file, base_dir, transform)
            lateral_tensor = load_and_transform_image(lateral_file, base_dir, transform)

            has_frontal = frontal_tensor is not None
            has_lateral = lateral_tensor is not None

            if not has_frontal and not has_lateral:
                continue

            if not has_frontal:
                frontal_tensor = torch.zeros(3, 512, 512, dtype=torch.float32)
            if not has_lateral:
                lateral_tensor = torch.zeros(3, 512, 512, dtype=torch.float32)

            frontal_batch = frontal_tensor.unsqueeze(0).to(device)
            lateral_batch = lateral_tensor.unsqueeze(0).to(device)
            has_lateral_tensor = torch.tensor([has_lateral], dtype=torch.bool, device=device)

            proj_vec, f_vec, l_vec = model(frontal_batch, lateral_batch, has_lateral_tensor)

            mesh_val = row['mesh'] if 'mesh' in row and pd.notna(row['mesh']) else ""
            prob_val = row['problems'] if 'problems' in row and pd.notna(row['problems']) else ""
            label_vec = extract_labels_from_text(mesh_val, prob_val)

            all_uids.append(uid)
            all_frontal_vecs.append(f_vec.cpu())
            all_lateral_vecs.append(l_vec.cpu())
            all_projected_vecs.append(proj_vec.cpu())
            all_has_frontal.append(has_frontal)
            all_has_lateral.append(has_lateral)
            all_labels.append(label_vec)

    final_uids = torch.tensor(all_uids, dtype=torch.long)
    final_frontal = torch.cat(all_frontal_vecs, dim=0)
    final_lateral = torch.cat(all_lateral_vecs, dim=0)
    final_projected = torch.cat(all_projected_vecs, dim=0)
    final_has_frontal = torch.tensor(all_has_frontal, dtype=torch.bool)
    final_has_lateral = torch.tensor(all_has_lateral, dtype=torch.bool)
    final_labels = torch.tensor(np.array(all_labels), dtype=torch.long)

    output_payload = {
        "uids": final_uids,
        "frontal_features": final_frontal,
        "lateral_features": final_lateral,
        "image_embeddings": final_projected,
        "has_frontal": final_has_frontal,
        "has_lateral": final_has_lateral,
        "labels": final_labels,
        "label_names": label_names
    }

    output_path = os.path.join(output_dir, "image_features.pt")
    torch.save(output_payload, output_path)

    print(f"\nExtraction complete.")
    print(f"Total processed cases: {len(final_uids)}")
    print(f"Frontal feature matrix shape: {final_frontal.shape}")
    print(f"Lateral feature matrix shape: {final_lateral.shape}")
    print(f"Combined image embedding matrix shape: {final_projected.shape}")
    print(f"Multi-label target matrix shape: {final_labels.shape}")
    print(f"Saved artifacts to: {output_path}")

if __name__ == "__main__":
    run_image_feature_extraction()
