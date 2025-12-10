import re
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple, Dict, List

import cv2
import numpy as np
import pytesseract
from pathlib import Path
import csv

logger = logging.getLogger(__name__)

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

@dataclass
class AuroraDetectorConfig:
    """Configuration for aurora detection."""
    max_size: int = 720

    green_h_min: int = 40
    green_h_max: int = 95
    green_s_min: int = 60
    green_v_min: int = 40

    morph_kernel_size: int = 5
    morph_open_iter: int = 1
    morph_close_iter: int = 1

    min_total_green_ratio: float = 0.005
    min_component_ratio: float = 0.001
    min_aspect_ratio: float = 2.0

    ignore_bottom_fraction: float = 0.15


class AuroraDetector:
    """Detector for aurora borealis in images."""

    def __init__(self, config: Optional[AuroraDetectorConfig] = None):
        self.cfg = config or AuroraDetectorConfig()

    def _resize_keep_aspect(self, img: np.ndarray) -> np.ndarray:
        """Resize image keeping aspect ratio."""
        h, w = img.shape[:2]
        max_dim = max(h, w)
        if max_dim <= self.cfg.max_size:
            return img
        scale = self.cfg.max_size / max_dim
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        """Preprocess image for detection."""
        img = self._resize_keep_aspect(img_bgr)
        return cv2.GaussianBlur(img, (3, 3), 0)

    def _mask_green_aurora(self, img_bgr: np.ndarray) -> np.ndarray:
        """Create mask for green aurora colors."""
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        lower = np.array(
            [self.cfg.green_h_min, self.cfg.green_s_min, self.cfg.green_v_min],
            dtype=np.uint8,
        )
        upper = np.array([self.cfg.green_h_max, 255, 255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower, upper)

        kernel = np.ones(
            (self.cfg.morph_kernel_size, self.cfg.morph_kernel_size), np.uint8
        )
        if self.cfg.morph_open_iter > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, kernel, iterations=self.cfg.morph_open_iter
            )
        if self.cfg.morph_close_iter > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel, iterations=self.cfg.morph_close_iter
            )

        return mask

    def _analyze_mask(self, mask: np.ndarray) -> Tuple[bool, Dict]:
        """Analyze mask to detect aurora."""
        h, w = mask.shape
        total_pixels = h * w

        green_pixels = cv2.countNonZero(mask)
        total_green_ratio = green_pixels / total_pixels

        stats_dict = {
            "total_green_pixels": int(green_pixels),
            "total_pixels": int(total_pixels),
            "total_green_ratio": float(total_green_ratio),
            "max_component_area": 0,
            "max_component_ratio": 0.0,
            "max_component_aspect_ratio": 0.0,
            "aurora_detected": False,
        }

        if total_green_ratio < self.cfg.min_total_green_ratio:
            return False, stats_dict

        # Ignore bottom fraction
        ignore_h = int(h * self.cfg.ignore_bottom_fraction)
        work_mask = mask.copy()
        if ignore_h > 0:
            work_mask[h - ignore_h : h, :] = 0

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            work_mask, connectivity=8
        )

        if num_labels <= 1:
            return False, stats_dict

        max_area = 0
        max_ratio = 0.0
        max_aspect = 0.0

        for label in range(1, num_labels):
            x, y, w_comp, h_comp, area = stats[label]
            if area <= 0:
                continue

            area_ratio = area / total_pixels
            aspect_ratio = max(w_comp, h_comp) / (min(w_comp, h_comp) + 1e-6)

            if area > max_area:
                max_area = area
                max_ratio = area_ratio
                max_aspect = aspect_ratio

        stats_dict["max_component_area"] = int(max_area)
        stats_dict["max_component_ratio"] = float(max_ratio)
        stats_dict["max_component_aspect_ratio"] = float(max_aspect)

        if (
            max_ratio >= self.cfg.min_component_ratio
            and max_aspect >= self.cfg.min_aspect_ratio
        ):
            stats_dict["aurora_detected"] = True
            return True, stats_dict

        return False, stats_dict

    def detect_aurora(
        self, img_bgr: np.ndarray
    ) -> Tuple[bool, Dict, np.ndarray, np.ndarray]:
        """
        Detect aurora in image.

        Returns:
            Tuple of (has_aurora, stats_dict, processed_img, mask)
        """
        img = self._preprocess(img_bgr)
        mask = self._mask_green_aurora(img)
        has_aurora, stats = self._analyze_mask(mask)
        return has_aurora, stats, img, mask

def _parse_timestamp_from_ocr_text(raw_text: str, location_name: str = "Unknown") -> Tuple[Optional[datetime], str]:
    """
    Попробовать аккуратно вытащить datetime из строки, которую дал Tesseract.
    Поддерживает:
    - DD-MM-YYYY HH:MM:SS
    - MM-DD-YYYY HH:MM:SS
    - DD/MM/YYYY HH:MM:SS
    а также кривые варианты вроде '239-11-202523:06:08', '29711/202523:40:39'.
    """
    # Убираем лишние переводы строк и дубль-пробелы
    text = " ".join(raw_text.split())

    # 1. Сначала находим время HH:MM:SS
    tmatch = re.search(r"(\d{1,2}:\d{2}:\d{2})", text)
    if not tmatch:
        logger.warning(f"[{location_name}] Time not found in OCR: '{text}'")
        return None, text

    time_str = tmatch.group(1)

    # Проверим, что это вообще похоже на время
    try:
        h, m, s = map(int, time_str.split(":"))
        if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
            logger.warning(f"[{location_name}] Invalid time in OCR: '{time_str}'")
            return None, text
    except ValueError:
        logger.warning(f"[{location_name}] Failed to parse time in OCR: '{time_str}'")
        return None, text

    # 2. Простой вариант: нормальная дата, как раньше
    simple_match = re.search(r"(\d{2}[-/]\d{2}[-/]\d{4})\s*" + re.escape(time_str), text)
    if simple_match:
        date_part = simple_match.group(1).replace("/", "-")
        for fmt in ["%d-%m-%Y %H:%M:%S", "%m-%d-%Y %H:%M:%S"]:
            try:
                dt = datetime.strptime(f"{date_part} {time_str}", fmt)
                normalized = dt.strftime("%d-%m-%Y %H:%M:%S")
                logger.info(f"[{location_name}] ✅ Parsed (simple): {normalized}")
                return dt, normalized
            except ValueError:
                pass
        # если формат есть, но сама дата невалидная (типа 39-11-2025), идём в сложный разбор

    # 3. Расширенные эвристики для кривого OCR

    # Всё, что до времени – это дата (с мусором)
    before_time = text[: tmatch.start()]

    # Ищем год – последняя группа из 4 цифр перед временем
    year_matches = list(re.finditer(r"(\d{4})", before_time))
    if not year_matches:
        logger.warning(f"[{location_name}] Year not found in OCR: '{text}'")
        return None, text

    year_match = year_matches[-1]
    year = int(year_match.group(1))
    year_start = year_match.start()

    # Всё перед годом – "день+месяц" с возможными лишними цифрами/символами
    dm_part = before_time[:year_start]
    dm_digits = "".join(ch for ch in dm_part if ch.isdigit())

    candidates = []

    # --- Стратегия 1: вид 'что-то-что-то-ГОД' (239-11-2025, 29-11-2025, 11-29-2025) ---
    m2 = re.search(r"(\d{2,3})\D+(\d{1,2})\D*$", dm_part)
    if m2:
        g1, g2 = m2.group(1), m2.group(2)

        def group_candidates(g: str) -> list[int]:
            """Вернём возможные значения дня/месяца из группы длиной 1–3 с учётом OCR-ошибок."""
            vals = []
            if len(g) == 1:
                vals.append(int(g))
            elif len(g) == 2:
                vals.append(int(g))
            elif len(g) == 3:
                # типичный случай: '239' вместо '29' (лишняя цифра в середине)
                # сначала пробуем первую и последнюю
                vals.append(int(g[0] + g[2]))  # 2_9 -> 29
                # потом первые две
                vals.append(int(g[:2]))        # 23_
                # и последние две
                vals.append(int(g[1:]))        # _39
            return [v for v in vals if 1 <= v <= 31]

        g1_vals = group_candidates(g1)
        g2_vals = group_candidates(g2)

        for d in g1_vals:
            for m_ in g2_vals:
                # европейский формат: D-M-Y
                if 1 <= m_ <= 12:
                    candidates.append(("DMY", d, m_))
                # американский формат: M-D-Y
                if 1 <= d <= 12:
                    candidates.append(("MDY", d, m_))

    # --- Стратегия 2: всё слеплено в одну группу цифр типа '29711/2025' ---
    if not candidates and len(dm_digits) >= 4:
        n = dm_digits
        L = len(n)
        # перебираем все возможные пары из подряд идущих двух цифр для дня и месяца,
        # допускаем, что между ними может быть 1 лишняя цифра
        for i in range(0, L - 3):
            day = int(n[i : i + 2])
            if not (1 <= day <= 31):
                continue
            for j in range(i + 2, L - 1):
                month = int(n[j : j + 2])
                if not (1 <= month <= 12):
                    continue
                candidates.append(("DMY", day, month))

    if not candidates:
        logger.warning(f"[{location_name}] Failed to build date candidates from OCR: '{text}'")
        return None, text

    # 4. Пробуем собрать datetime из кандидатов (сначала DMY, потом MDY)
    for fmt, d, m_ in candidates:
        try:
            if fmt == "DMY":
                dt = datetime(year, m_, d, h, m, s)
            else:  # MDY
                dt = datetime(year, d, m_, h, m, s)
            normalized = dt.strftime("%d-%m-%Y %H:%M:%S")
            logger.info(f"[{location_name}] ✅ Parsed (heuristic): {normalized}")
            return dt, normalized
        except ValueError:
            continue

    logger.warning(f"[{location_name}] Failed to parse datetime from OCR: '{text}'")
    return None, text

def read_timestamp_from_image(
    img_bgr: np.ndarray, location_name: str = "Unknown"
) -> Tuple[Optional[datetime], str]:
    """
    Read timestamp from image using OCR.

    Args:
        img_bgr: Image in BGR format
        location_name: Name of location for logging

    Returns:
        Tuple of (datetime_object or None, raw_text)
    """
    h, w = img_bgr.shape[:2]

    # Extract ROI with timestamp (top-left area) - увеличиваем область
    roi = img_bgr[0 : int(0.25 * h), 0 : int(0.60 * w)]

    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Resize to improve OCR accuracy
    scale_factor = 2.0
    gray_resized = cv2.resize(
        gray, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC
    )

    # Apply Gaussian blur
    gray_resized = cv2.GaussianBlur(gray_resized, (3, 3), 0)

    # Try both normal and inverted threshold
    _, th = cv2.threshold(
        gray_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    th_inv = cv2.bitwise_not(th)

    # Try different PSM modes for better recognition
    configs = [
        r"--psm 10 --oem 3 -c tessedit_char_whitelist=0123456789:-/ ",
        r"--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789:-/ ",
        r"--psm 6 --oem 3 -c tessedit_char_whitelist=0123456789:-/ ",
    ]

    best_text = ""
    best_score = 0

    try:
        for config in configs:
            text1 = pytesseract.image_to_string(th, config=config).strip()
            text2 = pytesseract.image_to_string(th_inv, config=config).strip()

            score1 = sum(c.isdigit() for c in text1)
            score2 = sum(c.isdigit() for c in text2)

            if score1 > best_score:
                best_score = score1
                best_text = text1
            if score2 > best_score:
                best_score = score2
                best_text = text2

        logger.info(f"[{location_name}] OCR recognized: '{best_text}'")
    except Exception as e:
        logger.error(f"[{location_name}] OCR failed: {e}")
        return None, ""

    raw_text = best_text.strip()

    # Parse date-time format: DD-MM-YYYY or MM-DD-YYYY or DD/MM/YYYY or MM/DD/YYYY
    # Support both "-" and "/" separators
    match = re.search(
        r"(\d{2}[-/]\d{2}[-/]\d{4})\s*(\d{2}:\d{2}:\d{2})", raw_text
    )
    if not match:
        logger.warning(
            f"[{location_name}] Timestamp not recognized in: '{raw_text}'"
        )
        return None, raw_text

    date_part = match.group(1)
    time_part = match.group(2)

    # Normalize separator to "-"
    date_normalized = date_part.replace("/", "-")
    normalized_text = f"{date_normalized} {time_part}"

    # Try both date formats: DD-MM-YYYY and MM-DD-YYYY
    for date_format in ["%d-%m-%Y %H:%M:%S", "%m-%d-%Y %H:%M:%S"]:
        try:
            dt = datetime.strptime(normalized_text, date_format)
            logger.info(
                f"[{location_name}] ✅ Parsed: {dt.strftime('%Y-%m-%d %H:%M:%S')}"
            )
            return dt, normalized_text
        except ValueError:
            continue

    logger.warning(f"[{location_name}] Failed to parse: '{normalized_text}'")
    return None, normalized_text


# ===================== ТЕСТОВЫЙ КОД ДЛЯ ПАПКИ img =====================


def process_image_folder(img_dir: Path) -> List[Dict]:
    """
    Пройти по папке с картинками, прогнать через детектор и OCR.

    Args:
        img_dir: путь к папке с изображениями

    Returns:
        Список словарей с результатами по каждому файлу.
    """
    detector = AuroraDetector()

    if not img_dir.exists() or not img_dir.is_dir():
        logger.error(f"Папка с изображениями не найдена: {img_dir}")
        return []

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in image_extensions]
    )

    if not image_files:
        logger.warning(f"В папке {img_dir} не найдено изображений.")
        return []

    results: List[Dict] = []

    logger.info(f"Найдено {len(image_files)} файлов в {img_dir}")

    for img_path in image_files:
        logger.info(f"Обработка файла: {img_path.name}")
        img = cv2.imread(str(img_path))
        if img is None:
            logger.error(f"Не удалось прочитать изображение: {img_path}")
            continue

        has_aurora, stats, processed_img, mask = detector.detect_aurora(img)
        ts, raw_text = read_timestamp_from_image(img, location_name=img_path.name)

        # Вывод в консоль
        print("\n" + "=" * 60)
        print(f"Файл: {img_path.name}")
        print(f"Северное сияние обнаружено: {has_aurora}")
        print(f"Статистика детектора:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        print(f"Распознанное время: {ts} (raw: '{raw_text}')")

        res_row = {
            "filename": img_path.name,
            "aurora_detected": has_aurora,
            "timestamp": ts.isoformat() if ts is not None else "",
            "timestamp_raw": raw_text,
            "total_green_pixels": stats.get("total_green_pixels", 0),
            "total_pixels": stats.get("total_pixels", 0),
            "total_green_ratio": stats.get("total_green_ratio", 0.0),
            "max_component_area": stats.get("max_component_area", 0),
            "max_component_ratio": stats.get("max_component_ratio", 0.0),
            "max_component_aspect_ratio": stats.get(
                "max_component_aspect_ratio", 0.0
            ),
        }
        results.append(res_row)

    # Краткая сводка
    total = len(results)
    aurora_count = sum(1 for r in results if r["aurora_detected"])
    print("\n" + "#" * 60)
    print(f"Всего обработано изображений: {total}")
    print(f"Северное сияние обнаружено на {aurora_count} из {total}")

    return results


def save_results_to_csv(results: List[Dict], output_path: Path) -> None:
    """
    Сохранить результаты в CSV файл.

    Args:
        results: список словарей-результатов
        output_path: путь к выходному CSV
    """
    if not results:
        logger.warning("Нет результатов для сохранения в CSV.")
        return

    fieldnames = list(results[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    logger.info(f"Результаты сохранены в {output_path}")


def main():
    # Базовая настройка логирования
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Папка img лежит рядом с этим файлом
    base_dir = Path(__file__).resolve().parent
    img_dir = base_dir / "img"

    logger.info(f"Использую папку с изображениями: {img_dir}")

    results = process_image_folder(img_dir)

    # Сохранение результатов в CSV рядом с модулем
    if results:
        csv_path = base_dir / "results.csv"
        save_results_to_csv(results, csv_path)


if __name__ == "__main__":
    main()
