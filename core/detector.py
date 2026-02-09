"""
Object Detection & Segmentation Engine
=======================================
Uses YOLOv8x-seg for labeled object detection with instance segmentation,
and FastSAM as a fallback for detecting any object type.
"""

import time
import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO, FastSAM


# 20 visually distinct colors for annotations (RGB)
COLORS = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    mask: np.ndarray  # Binary mask (0/255), same size as original image
    area: int
    source: str  # "yolo" or "fastsam"


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    inference_time_ms: float = 0.0


class ObjectDetector:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self._yolo_model = None
        self._fastsam_model = None

    def _load_yolo(self) -> YOLO:
        if self._yolo_model is None:
            path = self.models_dir / "yolov8x-seg.pt"
            print(f"Loading YOLOv8x-seg from {path}...", flush=True)
            self._yolo_model = YOLO(str(path))
            print("YOLOv8x-seg loaded.")
        return self._yolo_model

    def _load_fastsam(self) -> FastSAM:
        if self._fastsam_model is None:
            path = self.models_dir / "FastSAM-x.pt"
            print(f"Loading FastSAM from {path}...", flush=True)
            self._fastsam_model = FastSAM(str(path))
            print("FastSAM loaded.")
        return self._fastsam_model

    # ---- Detection modes ----

    def detect_yolo(self, image_np: np.ndarray, conf: float = 0.25,
                    iou: float = 0.7) -> DetectionResult:
        """Primary detection using YOLOv8x-seg. Returns labeled detections."""
        model = self._load_yolo()
        h_img, w_img = image_np.shape[:2]

        t0 = time.time()
        results = model(
            image_np, device="cpu", retina_masks=True,
            imgsz=640, conf=conf, iou=iou, verbose=False
        )
        elapsed = (time.time() - t0) * 1000

        result = results[0] if isinstance(results, list) else results
        detections = []

        if result.boxes is not None and result.masks is not None:
            for i in range(len(result.boxes)):
                box = result.boxes[i]
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                confidence = float(box.conf[0])
                bbox = tuple(box.xyxy[0].cpu().numpy().astype(int).tolist())

                mask_np = result.masks.data[i].cpu().numpy()
                if mask_np.shape[0] != h_img or mask_np.shape[1] != w_img:
                    mask_np = cv2.resize(mask_np, (w_img, h_img),
                                         interpolation=cv2.INTER_LINEAR)
                mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
                area = int(np.sum(mask_binary > 0))

                detections.append(Detection(
                    class_name=cls_name,
                    confidence=confidence,
                    bbox=bbox,
                    mask=mask_binary,
                    area=area,
                    source="yolo",
                ))

        return DetectionResult(detections=detections, inference_time_ms=elapsed)

    def detect_fastsam(self, image_np: np.ndarray, conf: float = 0.3,
                       iou: float = 0.8) -> DetectionResult:
        """Fallback detection using FastSAM. Detects any object type (unlabeled)."""
        model = self._load_fastsam()
        h_img, w_img = image_np.shape[:2]

        t0 = time.time()
        results = model(
            image_np, device="cpu", retina_masks=True,
            imgsz=1024, conf=conf, iou=iou, verbose=False
        )
        elapsed = (time.time() - t0) * 1000

        result = results[0] if isinstance(results, list) else results

        if result.masks is None:
            return DetectionResult(detections=[], inference_time_ms=elapsed)

        # 1. Collect candidate masks
        raw_masks = []
        for i, mask_tensor in enumerate(result.masks.data):
            mask_np = mask_tensor.cpu().numpy()
            if mask_np.shape[0] != h_img or mask_np.shape[1] != w_img:
                mask_np = cv2.resize(mask_np, (w_img, h_img),
                                     interpolation=cv2.INTER_LINEAR)
            mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
            area = int(np.sum(mask_binary > 0))

            # Filter background and tiny noise
            if area > (h_img * w_img * 0.95): continue
            if area < (h_img * w_img * 0.0001): continue

            y_indices, x_indices = np.where(mask_binary > 0)
            if len(y_indices) == 0: continue

            raw_masks.append({
                'id': i,
                'mask': mask_binary,
                'area': area,
                'bbox': (int(np.min(x_indices)), int(np.min(y_indices)), 
                         int(np.max(x_indices)), int(np.max(y_indices)))
            })

        # 2. "PERFECT CUT" FILTERING
        # Sort small to large for hierarchy building
        raw_masks.sort(key=lambda x: x['area'])
        
        # Build strict containment hierarchy
        for i in range(len(raw_masks)):
            raw_masks[i]['children'] = []
            for j in range(i):
                intersection = cv2.bitwise_and(raw_masks[j]['mask'], raw_masks[i]['mask'])
                intersect_area = np.sum(intersection > 0)
                if intersect_area / raw_masks[j]['area'] > 0.9: # Strict containment
                    raw_masks[i]['children'].append(j)

        discard_ids = set()
        
        # Part A: Prune Shrapnel (Parts < 20% of Parent)
        for i in range(len(raw_masks)):
            for parent_idx in range(i+1, len(raw_masks)):
                if i in raw_masks[parent_idx]['children']:
                    if raw_masks[i]['area'] / raw_masks[parent_idx]['area'] < 0.20:
                        discard_ids.add(raw_masks[i]['id'])
                        break

        # Part B: Aggressive Group Dissolution
        for i in range(len(raw_masks)-1, -1, -1):
            m = raw_masks[i]
            if m['id'] in discard_ids: continue
            
            living_children = [raw_masks[c] for c in m['children'] if raw_masks[c]['id'] not in discard_ids]
            
            if len(living_children) >= 2:
                total_child_area = sum(c['area'] for c in living_children)
                union_mask = np.zeros_like(m['mask'])
                for c in living_children:
                    union_mask = cv2.bitwise_or(union_mask, c['mask'])
                union_area = np.sum(union_mask > 0)
                
                disjoint_ratio = total_child_area / union_area if union_area > 0 else 0
                if disjoint_ratio < 1.4: # Low overlap between pieces -> Parent is a GROUP
                    discard_ids.add(m['id'])
                else:
                    # Parent is a "Whole", children are redundant sub-parts
                    for c in m['children']:
                        discard_ids.add(raw_masks[c]['id'])
            elif len(living_children) == 1:
                # Discard child, keep parent
                discard_ids.add(living_children[0]['id'])

        # Part C: Global Redundancy Filter (Tight NMS)
        remaining = [m for m in raw_masks if m['id'] not in discard_ids]
        remaining.sort(key=lambda x: x['area'], reverse=True)
        
        final_detections = []
        for m in remaining:
            too_redundant = False
            for accepted in final_detections:
                intersection = np.sum(cv2.bitwise_and(m['mask'], accepted.mask) > 0)
                # Intersection-over-Smaller to catch nested duplicates
                if intersection / m['area'] > 0.4:
                    too_redundant = True
                    break
            
            if not too_redundant:
                final_detections.append(Detection(
                    class_name=f"Object {len(final_detections) + 1}",
                    confidence=1.0,
                    bbox=m['bbox'],
                    mask=m['mask'],
                    area=m['area'],
                    source="fastsam",
                ))

        return DetectionResult(detections=final_detections, inference_time_ms=elapsed)

    def detect_smart(self, image_np: np.ndarray, yolo_conf: float = 0.25,
                     fastsam_conf: float = 0.3) -> DetectionResult:
        """Combined: YOLO first for labeled detections, FastSAM fills gaps."""
        t0 = time.time()

        yolo_result = self.detect_yolo(image_np, conf=yolo_conf)
        fastsam_result = self.detect_fastsam(image_np, conf=fastsam_conf)

        elapsed = (time.time() - t0) * 1000
        h_img, w_img = image_np.shape[:2]

        # Build coverage mask from YOLO detections
        covered = np.zeros((h_img, w_img), dtype=np.uint8)
        for det in yolo_result.detections:
            covered = cv2.bitwise_or(covered, det.mask)

        # Keep FastSAM detections that aren't already covered by YOLO
        extra = []
        unknown_idx = 1
        for det in fastsam_result.detections:
            overlap = np.sum(cv2.bitwise_and(det.mask, covered) > 0)
            if det.area > 0 and overlap / det.area < 0.5:
                det.class_name = f"Unknown Object {unknown_idx}"
                det.source = "fastsam"
                extra.append(det)
                unknown_idx += 1

        merged = yolo_result.detections + extra
        return DetectionResult(detections=merged, inference_time_ms=elapsed)

    # ---- Visualization ----

    def draw_annotated(self, image_np: np.ndarray,
                       detections: List[Detection]) -> Image.Image:
        """Draw bounding boxes with class labels and confidence on the image."""
        img_pil = Image.fromarray(image_np)
        overlay = img_pil.copy()
        draw = ImageDraw.Draw(overlay)

        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
        except (OSError, IOError):
            try:
                font = ImageFont.truetype("Arial.ttf", 18)
            except (OSError, IOError):
                font = ImageFont.load_default()

        for i, det in enumerate(detections):
            color = COLORS[i % len(COLORS)]
            x1, y1, x2, y2 = det.bbox

            # Draw semi-transparent mask overlay
            mask_overlay = Image.new("RGBA", img_pil.size, (0, 0, 0, 0))
            mask_draw = ImageDraw.Draw(mask_overlay)
            mask_img = Image.fromarray(det.mask)
            fill_color = color + (60,)  # 60/255 alpha
            mask_draw.bitmap((0, 0), mask_img, fill=fill_color)
            overlay = Image.alpha_composite(overlay.convert("RGBA"), mask_overlay)

            # Draw bounding box
            draw2 = ImageDraw.Draw(overlay)
            draw2.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # Label text
            if det.source == "fastsam":
                label = det.class_name
            else:
                label = f"{det.class_name} {det.confidence:.0%}"

            text_bbox = draw2.textbbox((0, 0), label, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]

            # Label background
            label_y = max(0, y1 - text_h - 8)
            draw2.rectangle(
                [x1, label_y, x1 + text_w + 8, label_y + text_h + 8],
                fill=color,
            )
            draw2.text((x1 + 4, label_y + 4), label, fill=(255, 255, 255),
                       font=font)

        return overlay.convert("RGB")

    # ---- Cutout generation ----

    def generate_cutouts(self, image_np: np.ndarray,
                         detections: List[Detection],
                         padding: int = 50,
                         mode: str = "crop") -> List[Tuple[Image.Image, str]]:
        """Extract each detected object as a separate image."""
        h_img, w_img = image_np.shape[:2]
        cutouts = []

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det.bbox
            x1_p = max(0, x1 - padding)
            y1_p = max(0, y1 - padding)
            x2_p = min(w_img, x2 + padding)
            y2_p = min(h_img, y2 + padding)

            if mode == "crop":
                crop = image_np[y1_p:y2_p, x1_p:x2_p]
                cutout_pil = Image.fromarray(crop)
            else:
                crop = image_np[y1_p:y2_p, x1_p:x2_p]
                mask_crop = det.mask[y1_p:y2_p, x1_p:x2_p]
                rgba = np.dstack((crop, mask_crop))
                cutout_pil = Image.fromarray(rgba, "RGBA")

            label = f"{det.class_name}"
            cutouts.append((cutout_pil, label))

        return cutouts
