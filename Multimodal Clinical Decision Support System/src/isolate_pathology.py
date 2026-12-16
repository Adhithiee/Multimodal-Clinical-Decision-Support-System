import os
import sys
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import torchvision.models as models
import torchvision.transforms as transforms

try:
    import torchxrayvision as xrv
    HAS_XRV = True
except ImportError:
    HAS_XRV = False

class DenseNetGradCAM:
    """
    Grad-CAM implementation specifically designed for DenseNet architectures
    (both torchvision DenseNet121 and TorchXRayVision DenseNet).
    Extracts class activation maps from the final dense block.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def generate_cam(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Computes Grad-CAM heatmap for a given class index.
        Returns a normalized 2D numpy array [0, 1] resized to the input's spatial dimensions.
        """
        self.model.zero_grad()
        output = self.model(input_tensor)

        if isinstance(output, tuple):
            output = output[0]

        score = output[0, class_idx]
        score.backward(retain_graph=True)

        gradients = self.gradients.detach()
        activations = self.activations.detach()

        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)

        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min + 1e-8)
        else:
            cam_norm = np.zeros_like(cam_np)

        target_h, target_w = input_tensor.shape[2], input_tensor.shape[3]
        cam_resized = cv2.resize(cam_norm, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        return cam_resized

def resolve_image_path(img_rel_path: str, base_dir: str) -> str:
    """Finds the absolute path for an image."""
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

def get_target_organ_mask(mask_rgb: np.ndarray, condition_type: str) -> np.ndarray:
    """
    Retrieves the corresponding organ mask based on the suspected condition:
      - Pulmonary findings (Pneumonia, Effusion, Atelectasis, Opacity) -> Both Lungs (Ch 0 | Ch 1)
      - Cardiac findings (Cardiomegaly) -> Heart (Ch 2)
      - Global/Other -> Entire Thoracic Mask
    """
    r_lung = (mask_rgb[:, :, 0] > 127).astype(np.uint8)
    l_lung = (mask_rgb[:, :, 1] > 127).astype(np.uint8)
    heart  = (mask_rgb[:, :, 2] > 127).astype(np.uint8)

    if condition_type.lower() in ["cardiomegaly", "heart", "enlarged heart"]:
        return heart
    elif condition_type.lower() in ["normal", "no acute abnormality"]:
        return (r_lung | l_lung).astype(np.uint8)
    else:
        return (r_lung | l_lung).astype(np.uint8)

def isolate_affected_regions(
    cam: np.ndarray,
    organ_mask: np.ndarray,
    r_lung_mask: np.ndarray,
    l_lung_mask: np.ndarray,
    peak_fraction: float = 0.50,
    min_lesion_area_px: int = 150
) -> dict:
    """
    Applies organ gating, adaptive peak thresholding, and contour analysis
    to isolate the affected region and bounding boxes.
    """
    gated_cam = cam * organ_mask

    organ_pixels = gated_cam[organ_mask > 0]
    if len(organ_pixels) == 0 or organ_pixels.max() < 0.05:
        return {
            "has_lesion": False,
            "binary_mask": np.zeros_like(organ_mask, dtype=np.uint8),
            "lesion_area_px": 0,
            "organ_area_px": int(organ_mask.sum()),
            "organ_involvement_pct": 0.0,
            "num_lesions": 0,
            "bounding_boxes": [],
            "laterality": "None"
        }

    peak_val = organ_pixels.max()
    threshold = peak_fraction * peak_val
    raw_binary = (gated_cam >= threshold).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_binary = cv2.morphologyEx(raw_binary, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(clean_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_bboxes = []
    final_lesion_mask = np.zeros_like(clean_binary, dtype=np.uint8)
    total_lesion_area = 0

    r_lung_overlap = 0
    l_lung_overlap = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_lesion_area_px:
            total_lesion_area += int(area)
            x, y, w, h = cv2.boundingRect(cnt)
            valid_bboxes.append([x, y, w, h])
            cv2.drawContours(final_lesion_mask, [cnt], -1, 1, thickness=-1)

            cnt_mask = np.zeros_like(clean_binary)
            cv2.drawContours(cnt_mask, [cnt], -1, 1, thickness=-1)
            r_lung_overlap += (cnt_mask & r_lung_mask).sum()
            l_lung_overlap += (cnt_mask & l_lung_mask).sum()

    organ_area = int(organ_mask.sum())
    involvement_pct = (total_lesion_area / organ_area * 100.0) if organ_area > 0 else 0.0

    if r_lung_overlap > 0 and l_lung_overlap > 0:
        laterality = "Bilateral"
    elif r_lung_overlap > 0:
        laterality = "Right Lung"
    elif l_lung_overlap > 0:
        laterality = "Left Lung"
    else:
        laterality = "Cardiac / Central"

    return {
        "has_lesion": len(valid_bboxes) > 0,
        "binary_mask": final_lesion_mask,
        "lesion_area_px": total_lesion_area,
        "organ_area_px": organ_area,
        "organ_involvement_pct": round(involvement_pct, 2),
        "num_lesions": len(valid_bboxes),
        "bounding_boxes": valid_bboxes,
        "laterality": laterality
    }

def create_pathology_overlay(
    img_gray: np.ndarray,
    organ_mask: np.ndarray,
    cam: np.ndarray,
    lesion_mask: np.ndarray,
    bboxes: list,
    condition_name: str,
    involvement_pct: float
) -> np.ndarray:
    """
    Renders an intuitive, radiologist-friendly clinical overlay:
      - Grayscale CXR base
      - Organ boundary marked with subtle blue outline
      - Pathology activation heatmap (gated inside organ)
      - Red/Amber bounding boxes around isolated affected regions
      - Text banner indicating disease & % organ involvement
    """
    if img_gray.max() <= 1.0:
        base_gray = (img_gray * 255).astype(np.uint8)
    else:
        base_gray = img_gray.astype(np.uint8)

    base_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    cam_uint8 = (cam * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    gated_indices = organ_mask > 0
    base_bgr[gated_indices] = (
        base_bgr[gated_indices] * 0.55 + heatmap_bgr[gated_indices] * 0.45
    ).astype(np.uint8)

    organ_contours, _ = cv2.findContours(organ_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base_bgr, organ_contours, -1, (240, 200, 50), thickness=1)

    for (x, y, w, h) in bboxes:
        cv2.rectangle(base_bgr, (x, y), (x + w, y + h), (30, 40, 240), 2)
        accent_len = min(12, w // 4, h // 4)
        cv2.line(base_bgr, (x, y), (x + accent_len, y), (0, 255, 255), 2)
        cv2.line(base_bgr, (x, y), (x, y + accent_len), (0, 255, 255), 2)

    banner_text = f"{condition_name}: {involvement_pct:.1f}% Organ Involved"
    cv2.rectangle(base_bgr, (10, 10), (10 + len(banner_text) * 11 + 20, 42), (0, 0, 0), -1)
    cv2.putText(
        base_bgr,
        banner_text,
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA
    )

    return base_bgr

def determine_primary_condition(mesh_str: str, problems_str: str) -> tuple:
    """
    Infers the primary clinical pathology from the patient report text.
    Returns (condition_name, class_idx, organ_type).
    """
    text = f"{str(mesh_str).lower()} {str(problems_str).lower()}"

    if "cardiomegaly" in text or "enlarged heart" in text:
        return "Cardiomegaly", 1, "heart"
    elif "effusion" in text or "blunting" in text:
        return "Pleural Effusion", 2, "lung"
    elif "atelectasis" in text or "collapse" in text:
        return "Pulmonary Atelectasis", 3, "lung"
    elif "consolidation" in text or "infiltrate" in text or "pneumonia" in text:
        return "Consolidation / Pneumonia", 4, "lung"
    elif "edema" in text or "congestion" in text:
        return "Pulmonary Edema", 5, "lung"
    elif "opacity" in text or "granuloma" in text or "nodule" in text:
        return "Lung Opacity / Nodule", 6, "lung"
    else:
        return "Normal / No Acute Finding", 0, "lung"

def run_pathology_isolation(
    limit: int = None,
    save_visuals: int = 20,
    peak_fraction: float = 0.50
):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_csv = os.path.join(base_dir, "processed_dataset.csv")
    mask_dir = os.path.join(base_dir, "images", "images_segmented")
    out_vis_dir = os.path.join(base_dir, "images", "pathology_visualizations")
    out_features_dir = os.path.join(base_dir, "extracted_features")
    out_csv = os.path.join(out_features_dir, "pathology_localizations.csv")
    out_pt = os.path.join(out_features_dir, "lesion_features.pt")

    os.makedirs(out_vis_dir, exist_ok=True)
    os.makedirs(out_features_dir, exist_ok=True)

    print("=================================================================")
    print("      PHASE 4C: ORGAN-GATED PATHOLOGY ISOLATION PIPELINE         ")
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computation Device: {device}")

    print("\n[Step 1/3] Loading DenseNet-121 Feature Extractor Backbone...")
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    target_layer = model.features.denseblock4.denselayer16.conv2
    model.to(device)
    model.eval()

    grad_cam = DenseNetGradCAM(model=model, target_layer=target_layer)

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("\n[Step 2/3] Performing Organ-Gated Lesion Isolation & Bounding Box Extraction...")
    results = []
    visuals_saved = 0
    pbar = tqdm(df.iterrows(), total=len(df), desc="Isolating Pathologies", unit="case")

    all_lesion_vectors = []
    all_uids = []

    for _, row in pbar:
        uid = int(row["uid"])
        mesh_val = row.get("mesh", "")
        prob_val = row.get("problems", "")

        condition_name, class_idx, organ_type = determine_primary_condition(mesh_val, prob_val)

        frontal_path = resolve_image_path(row.get("frontal_images", ""), base_dir)
        mask_path = os.path.join(mask_dir, f"{uid}_mask.png")

        has_mask = os.path.exists(mask_path)
        has_image = frontal_path is not None and os.path.exists(frontal_path)

        if not has_image or not has_mask:
            results.append({
                "uid": uid,
                "suspected_condition": condition_name,
                "target_organ": organ_type,
                "has_lesion": False,
                "num_lesions": 0,
                "lesion_area_px": 0,
                "organ_area_px": 0,
                "organ_involvement_pct": 0.0,
                "primary_bbox_x": 0,
                "primary_bbox_y": 0,
                "primary_bbox_w": 0,
                "primary_bbox_h": 0,
                "laterality": "None"
            })
            all_lesion_vectors.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            all_uids.append(uid)
            continue

        if condition_name == "Normal / No Acute Finding":
            results.append({
                "uid": uid,
                "suspected_condition": condition_name,
                "target_organ": organ_type,
                "has_lesion": False,
                "num_lesions": 0,
                "lesion_area_px": 0,
                "organ_area_px": 0,
                "organ_involvement_pct": 0.0,
                "primary_bbox_x": 0,
                "primary_bbox_y": 0,
                "primary_bbox_w": 0,
                "primary_bbox_h": 0,
                "laterality": "None"
            })
            all_lesion_vectors.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            all_uids.append(uid)
            continue

        try:
            img_pil = Image.open(frontal_path).convert("RGB")
            img_tensor = transform(img_pil).unsqueeze(0).to(device)

            mask_bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
            mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)

            r_lung = (mask_rgb[:, :, 0] > 127).astype(np.uint8)
            l_lung = (mask_rgb[:, :, 1] > 127).astype(np.uint8)
            organ_mask = get_target_organ_mask(mask_rgb, condition_name)

            cam = grad_cam.generate_cam(img_tensor, class_idx=class_idx)

            iso_info = isolate_affected_regions(
                cam=cam,
                organ_mask=organ_mask,
                r_lung_mask=r_lung,
                l_lung_mask=l_lung,
                peak_fraction=peak_fraction,
                min_lesion_area_px=150
            )

            bboxes = iso_info["bounding_boxes"]
            primary_box = bboxes[0] if len(bboxes) > 0 else [0, 0, 0, 0]

            results.append({
                "uid": uid,
                "suspected_condition": condition_name,
                "target_organ": organ_type,
                "has_lesion": iso_info["has_lesion"],
                "num_lesions": iso_info["num_lesions"],
                "lesion_area_px": iso_info["lesion_area_px"],
                "organ_area_px": iso_info["organ_area_px"],
                "organ_involvement_pct": iso_info["organ_involvement_pct"],
                "primary_bbox_x": primary_box[0],
                "primary_bbox_y": primary_box[1],
                "primary_bbox_w": primary_box[2],
                "primary_bbox_h": primary_box[3],
                "laterality": iso_info["laterality"]
            })

            l_vec = [
                1.0 if iso_info["has_lesion"] else 0.0,
                float(iso_info["num_lesions"]),
                float(iso_info["lesion_area_px"]),
                float(iso_info["organ_involvement_pct"]),
                float(primary_box[2]),
                float(primary_box[3])
            ]
            all_lesion_vectors.append(l_vec)
            all_uids.append(uid)

            if visuals_saved < save_visuals and iso_info["has_lesion"]:
                img_gray = np.array(img_pil.convert("L"), dtype=np.uint8)
                vis_img = create_pathology_overlay(
                    img_gray=img_gray,
                    organ_mask=organ_mask,
                    cam=cam,
                    lesion_mask=iso_info["binary_mask"],
                    bboxes=bboxes,
                    condition_name=condition_name,
                    involvement_pct=iso_info["organ_involvement_pct"]
                )
                vis_path = os.path.join(out_vis_dir, f"{uid}_{condition_name.split()[0]}_localized.png")
                cv2.imwrite(vis_path, vis_img)
                visuals_saved += 1

        except Exception as e:
            print(f"Error processing case UID {uid}: {e}")
            continue

    grad_cam.remove_hooks()

    print("\n[Step 3/3] Saving Pathology Localization Artifacts...")
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(out_csv, index=False)
    print(f" • Tabular summary exported to: {out_csv}")

    if len(all_lesion_vectors) > 0:
        lesion_tensor = torch.tensor(all_lesion_vectors, dtype=torch.float32)
        payload = {
            "uids": torch.tensor(all_uids, dtype=torch.long),
            "lesion_features": lesion_tensor,
            "feature_names": [
                "has_lesion",
                "num_lesions",
                "lesion_area_px",
                "organ_involvement_pct",
                "bbox_width",
                "bbox_height"
            ]
        }
        torch.save(payload, out_pt)
        print(f" • Feature tensor exported to: {out_pt} (Shape: {list(lesion_tensor.shape)})")

    print(f" • High-resolution visualization previews saved to: {out_vis_dir}")
    print("\n=================================================================")
    print("            PATHOLOGY ISOLATION PIPELINE COMPLETE                ")
    print("=================================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Organ-Gated Pathology Isolation Pipeline")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of processed records")
    parser.add_argument("--save_visuals", type=int, default=20, help="Number of preview overlays to save")
    parser.add_argument("--peak_fraction", type=float, default=0.50, help="Adaptive peak threshold fraction")
    args = parser.parse_args()

    run_pathology_isolation(
        limit=args.limit,
        save_visuals=args.save_visuals,
        peak_fraction=args.peak_fraction
    )
