"""
BeyondColor — SAM Segmenter (Production Ready)
Фильтры: Solidity (против текста), Color Distance (против фона), Area (против шума)
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from PIL import Image

# ── Константы цветов и паттернов ──────────────────────────────────────────────

def _pixel_hue_name(r: float, g: float, b: float) -> str | None:
    max_c, min_c = max(r, g, b), min(r, g, b)
    delta = max_c - min_c

    # Игнорируем серый, черный и очень светлый (фон/оси)
    if delta < 35 or max_c < 30 or min_c > 245:
        return None

    saturation = delta / max_c if max_c > 0 else 0
    if saturation < 0.25: 
        return None

    if max_c == r:
        h = 60 * (((g - b) / delta) % 6)
    elif max_c == g:
        h = 60 * (((b - r) / delta) + 2)
    else:
        h = 60 * (((r - g) / delta) + 4)
    if h < 0: h += 360

    if h < 10 or h >= 350:   return "red"
    if h < 40:                return "orange"
    if h < 70:                return "yellow"
    if h < 150:               return "green"
    if h < 255:               return "blue"
    if h < 315:               return "purple"
    return "red"

COLOR_TO_PATTERN = {
    "red":           ("diagonal_stripes",  (220, 50,  30)),
    "orange":        ("horizontal_lines",  (220, 100,  0)),
    "yellow":        ("checkerboard",      (200, 180,  0)),
    "green":         ("dots",              ( 0, 160, 80)),
    "blue":          ("crosshatch",        ( 50,  90, 210)),
    "purple":        ("vertical_lines",    (120,  50, 200)),
}

@dataclass
class ColoredSegment:
    mask: np.ndarray
    color_name: str
    pattern: str
    pattern_color: tuple
    mean_rgb: tuple[int,int,int]
    area: int
    predicted_iou: float
    stability_score: float

# ── Основной класс сегментации ───────────────────────────────────────────────

class SAMSegmenter:
    def __init__(self, mask_generator):
        self.mask_generator = mask_generator

    def segment(
        self,
        image: Image.Image,
        min_area: int = 150,           
        max_area_ratio: float = 0.4,  
    ) -> list[ColoredSegment]:
        import cv2
        import numpy as np
        
        arr = np.array(image.convert("RGB"))
        h_img, w_img, _ = arr.shape
        total_pixels = h_img * w_img

        # 1. Считаем средний цвет фона по краям (референс)
        edges = np.concatenate([arr[:5, :, :], arr[-5:, :, :], arr[:, :5, :], arr[:, -5:, :]], axis=None).reshape(-1, 3)
        bg_color_avg = edges.mean(axis=0)

        raw_masks = self.mask_generator.generate(arr)
        
        all_found = []
        allowed_colors = set()

        for raw in raw_masks:
            mask = raw["segmentation"]
            area = int(mask.sum())
            bbox = raw["bbox"] # [x, y, w, h]
            
            # --- 1. ГЕОМЕТРИЯ (Главный щит от текста) ---
            # Плотность (Solidity)
            bbox_area = bbox[2] * bbox[3]
            solidity = area / bbox_area if bbox_area > 0 else 0
            
            # Текст "дырявый", столбцы — монолитные. 
            # 0.65 — хороший порог, чтобы не отсечь столбцы с градиентом.
            if solidity < 0.65:
                continue

            # --- 2. ЦВЕТОВОЙ АНАЛИЗ (HSV) ---
            pixels = arr[mask]
            if len(pixels) == 0: continue
            
            mean_rgb = pixels.mean(axis=0).astype(np.uint8)
            hsv = cv2.cvtColor(np.array([[mean_rgb]]), cv2.COLOR_RGB2HSV)[0][0]
            
            # saturation = hsv[1], value = hsv[2]
            
            # СНИЖАЕМ порог насыщенности до 25 (было 50-60). 
            # Это позволит ловить очень бледные цвета.
            if hsv[1] < 25: 
                continue
            
            # Убираем только совсем белый/черный
            if hsv[2] > 252 or hsv[2] < 25:
                continue

            # Дистанция до фона
            if np.linalg.norm(mean_rgb - bg_color_avg) < 40:
                continue

            # --- 3. КЛАССИФИКАЦИЯ ---
            color_name, pattern, pat_color, res_mean_rgb, colored_frac = self._classify_region(pixels)

            # --- 4. ЛОГИКА ЛЕГЕНДЫ И СТОЛБЦОВ ---
            # Квадратики легенды обычно очень маленькие (< 1% площади)
            is_legend_candidate = area < (total_pixels * 0.015)
            
            if is_legend_candidate:
                # Если это маленький плотный квадрат — запоминаем цвет
                aspect_ratio = bbox[2] / bbox[3] if bbox[3] > 0 else 0
                if 0.7 < aspect_ratio < 1.4:
                    allowed_colors.add(color_name)
                continue 

            # Для столбцов проверяем минимальную площадь
            if area >= min_area:
                all_found.append(ColoredSegment(
                    mask=mask,
                    color_name=color_name,
                    pattern=pattern,
                    pattern_color=pat_color,
                    mean_rgb=tuple(res_mean_rgb),
                    area=area,
                    predicted_iou=raw.get("predicted_iou", 0.0),
                    stability_score=raw.get("stability_score", 0.0),
                ))

        # --- 5. ФИЛЬТРАЦИЯ ПО ЛЕГЕНДЕ ---
        # Если мы нашли хоть какие-то цвета в легенде, оставляем только их.
        # Если легенда не считалась — возвращаем всё найденное (fallback).
        if allowed_colors:
            return [s for s in all_found if s.color_name in allowed_colors]
        
        return sorted(all_found, key=lambda s: -s.area)

    @staticmethod
    def _classify_region(pixels: np.ndarray, sample_n: int = 1000) -> tuple:
        if len(pixels) > sample_n:
            idx = np.random.choice(len(pixels), sample_n, replace=False)
            pixels = pixels[idx]

        mean_rgb = tuple(int(v) for v in pixels.mean(axis=0))
        counts: dict[str, int] = {}
        total_colored = 0

        for px in pixels:
            name = _pixel_hue_name(float(px[0]), float(px[1]), float(px[2]))
            if name:
                counts[name] = counts.get(name, 0) + 1
                total_colored += 1

        colored_frac = total_colored / len(pixels)

        if not counts:
            return ("unknown", "diagonal_stripes", (120, 120, 120), mean_rgb, 0.0)

        dominant = max(counts, key=counts.__getitem__)
        pattern, pat_color = COLOR_TO_PATTERN.get(dominant, ("diagonal_stripes", (120, 120, 120)))

        return (dominant, pattern, pat_color, mean_rgb, colored_frac)

def deduplicate_segments(segments: list[ColoredSegment], iou_threshold: float = 0.7) -> list[ColoredSegment]:
    if len(segments) <= 1: return segments
    kept = []
    for seg in segments:
        dominated = False
        for other in kept:
            intersection = int((seg.mask & other.mask).sum())
            union = int((seg.mask | other.mask).sum())
            iou = intersection / union if union > 0 else 0.0
            if iou > iou_threshold:
                dominated = True
                break
        if not dominated:
            kept.append(seg)
    return kept