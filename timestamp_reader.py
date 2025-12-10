from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from datetime import datetime, date, time
import re

import numpy as np
import cv2
import easyocr


# ---------- Enum локаций ----------

class Location(Enum):
    GORA = "gora"
    KENT = "kent"
    KILP = "kilp"
    KOLA = "kola"
    LAPL = "lapl"
    PARK = "park"
    PUSHNOI = "pushnoi"
    TULOMA = "tuloma"
    VERH_TULOMA = "verh-tuloma"


def location_from_name(name: str) -> Location:
    key = name.strip().upper().replace("-", "_")
    return Location[key]


# ---------- ROI в системе Paint ----------

@dataclass
class RoiPaint:
    # (x_bl, y_bl) — левая нижняя, (x_tr, y_tr) — правая верхняя
    x_bl: int
    y_bl: int
    x_tr: int
    y_tr: int


@dataclass
class LocationRois:
    date: RoiPaint
    time: RoiPaint


LOCATION_ROIS: Dict[Location, LocationRois] = {
    Location.GORA: LocationRois(
        date=RoiPaint(25, 30, 200, 0),
        time=RoiPaint(200, 30, 340, 0),
    ),
    Location.KENT: LocationRois(
        date=RoiPaint(40, 30, 210, 0),
        time=RoiPaint(215, 30, 360, 0),
    ),
    Location.KILP: LocationRois(
        date=RoiPaint(40, 80, 221, 35),
        time=RoiPaint(221, 80, 365, 35),
    ),
    Location.KOLA: LocationRois(
        date=RoiPaint(25, 30, 200, 0),
        time=RoiPaint(200, 30, 345, 0),
    ),
    Location.LAPL: LocationRois(
        date=RoiPaint(50, 115, 225, 70),
        time=RoiPaint(290, 110, 435, 75),
    ),
    Location.PARK: LocationRois(
        date=RoiPaint(55, 45, 230, 15),
        time=RoiPaint(230, 50, 380, 10),
    ),
    Location.PUSHNOI: LocationRois(
        date=RoiPaint(25, 75, 200, 40),
        time=RoiPaint(265, 75, 400, 35),
    ),
    Location.TULOMA: LocationRois(
        date=RoiPaint(25, 45, 200, 10),
        time=RoiPaint(200, 45, 340, 10),
    ),
    Location.VERH_TULOMA: LocationRois(
        date=RoiPaint(35, 85, 215, 50),
        time=RoiPaint(215, 85, 360, 50),
    ),
}

TARGET_WIDTH = 1280
TARGET_HEIGHT = 720


# ---------- Конвертация ROI в срез OpenCV ----------

def roi_paint_to_slice(roi: RoiPaint, img_shape) -> Tuple[int, int, int, int]:
    """
    ROI из координат Paint -> (x1, y1, x2, y2) для img[y1:y2, x1:x2].
    """
    height, width = img_shape[:2]

    x1 = roi.x_bl
    x2 = roi.x_tr
    y1 = roi.y_tr
    y2 = roi.y_bl

    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    return x1, y1, x2, y2


def get_date_time_crops(image_path: Path, location_name: str):
    """
    Загружает изображение, ресайзит до 1280x720 и по location_name
    делает кропы даты и времени.
    """
    loc = location_from_name(location_name)
    rois = LOCATION_ROIS[loc]

    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {image_path}")

    # Приводим ВСЕ кадры к 1280x720 (как в Paint-разметке)
    img = cv2.resize(img, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)

    x1_d, y1_d, x2_d, y2_d = roi_paint_to_slice(rois.date, img.shape)
    date_crop = img[y1_d:y2_d, x1_d:x2_d]

    x1_t, y1_t, x2_t, y2_t = roi_paint_to_slice(rois.time, img.shape)
    time_crop = img[y1_t:y2_t, x1_t:x2_t]

    return date_crop, time_crop


# ---------- Препроцессинг ----------

def preprocess_crop(crop):
    """
    Жёсткий препроцессинг маленького кропа с датой/временем:
    gray -> blur -> CLAHE -> white top-hat -> resize x3 -> Otsu -> dilation -> RGB.
    """
    if crop is None or crop.size == 0:
        return crop

    # В градации серого
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Лёгкое размытие, чтобы убрать мелкий шум
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Локальное повышение контраста (цифры светлее фона)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # White top-hat: подчёркиваем маленькие светлые объекты на фоне
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_tophat)

    # Увеличиваем кроп (цифры будут толще и легче читаемы)
    h, w = tophat.shape[:2]
    scale = 3.0
    tophat = cv2.resize(
        tophat,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_CUBIC,
    )

    # Жёсткая бинаризация Otsu
    _, th = cv2.threshold(
        tophat,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    # Немного утолщим цифры (чтобы не были “дырявыми”)
    kernel = np.ones((2, 2), np.uint8)
    th = cv2.dilate(th, kernel, iterations=1)

    # EasyOCR ожидает 3-канальное изображение
    proc = cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)
    return proc


def save_failed_image_and_crops(
    image_path: Path,
    location_name: str,
    dt: Optional[datetime],
    date_texts: List[str],
    time_texts: List[str],
):
    """
    Сохраняет исходное изображение и кропы даты/времени,
    если распознать дату/время не удалось.
    """
    out_dir = Path("debug_failed") / location_name
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(image_path))
    if img is not None:
        cv2.imwrite(str(out_dir / image_path.name), img)

    # заодно сохраним кропы, чтобы видно было, что именно отдавали в OCR
    try:
        date_crop, time_crop = get_date_time_crops(image_path, location_name)
        cv2.imwrite(str(out_dir / f"{image_path.stem}_date.jpg"), date_crop)
        cv2.imwrite(str(out_dir / f"{image_path.stem}_time.jpg"), time_crop)
    except Exception as e:
        print(f" [WARN] Не удалось сохранить кропы для {image_path}: {e}")


def save_preprocessed_crop(
    proc_rgb,
    image_path: Path,
    location_name: str,
    kind: str,  # "date" или "time"
):
    """
    Сохраняет кроп после препроцессинга (то, что уходит в OCR),
    если включён режим сохранения.
    """
    out_dir = Path("debug_preprocessed") / location_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # proc_rgb в RGB, cv2.imwrite ждёт BGR
    proc_bgr = cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2BGR)
    out_path = out_dir / f"{image_path.stem}_{kind}_prep.jpg"
    cv2.imwrite(str(out_path), proc_bgr)


# ---------- OCR ----------

def ocr_crop(
    reader: easyocr.Reader,
    crop,
    save_preprocessed: bool = False,
    image_path: Optional[Path] = None,
    location_name: Optional[str] = None,
    kind: str = "",
) -> List[str]:
    """
    OCR для одного кропа, опционально сохраняет препроцессинг.
    """
    proc = preprocess_crop(crop)

    if save_preprocessed and image_path is not None and location_name is not None and kind:
        save_preprocessed_crop(proc, image_path, location_name, kind)

    result = reader.readtext(
        proc,
        detail=0,
        allowlist="0123456789-:/."  # всё, что нужно для дат/времени
    )
    return result


# ---------- Парсинг даты / времени ----------

DATE_PATTERN = r"\d{1,4}[\/\.\-]\d{1,2}[\/\.\-]\d{2,4}"
TIME_PATTERN = r"\d{1,2}[:.]\d{2}(?:[:.]\d{2})?"

DATE_FORMATS = [
    "%m-%d-%Y", "%m/%d/%Y", "%m.%d.%Y",
    "%m-%d-%y", "%m/%d/%y", "%m.%d.%y",
    "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y",
    "%d-%m-%y", "%d/%m/%y", "%d.%m.%y",
    "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d",
]

TIME_FORMATS = ["%H:%M:%S", "%H:%M"]


def clean_date_candidate(s: str) -> str:
    # оставляем только цифры и разделители
    s = re.sub(r"[^0-9/\-\.]", "", s)
    s = s.strip()
    # нормализуем все разделители к '-'
    s = re.sub(r"[\/\.]", "-", s)
    # вытаскиваем ровно форму dd-mm-yyyy / mm-dd-yyyy / yyyy-mm-dd
    m = re.match(r"(\d{1,2}-\d{1,2}-\d{4})", s)
    if m:
        s = m.group(1)
    return s


def clean_time_candidate(s: str) -> str:
    """
    Нормализует строку времени.
    Если во входе 6 цифр подряд (типа '194034', '1940:34', '19:4034'),
    то приводим к формату 'HH:MM:SS' = '19:40:34'.
    """
    # оставляем только цифры, двоеточия и точки
    s = re.sub(r"[^0-9:.]", "", s)
    s = s.strip()
    s = s.replace(".", ":")

    # если уже нормальный формат H:MM или H:MM:SS — оставляем
    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", s):
        return s

    # вытаскиваем только цифры
    digits = re.sub(r"\D", "", s)

    # кейс 6+ цифр: HHMMSS
    if len(digits) >= 6:
        digits = digits[:6]
        hh = digits[0:2]
        mm = digits[2:4]
        ss = digits[4:6]
        return f"{hh}:{mm}:{ss}"

    # кейс 4 цифры: HHMM
    if len(digits) == 4:
        hh = digits[0:2]
        mm = digits[2:4]
        return f"{hh}:{mm}"

    # fallback — старое поведение
    parts = s.split(":")
    if len(parts) > 3:
        parts = parts[:3]
        s = ":".join(parts)
    return s


def fix_verh_tuloma_date_strings(texts: List[str]) -> List[str]:
    """
    Спец-фиксы только для VERH_TULOMA:
    - '11429-2025' -> '11-29-2025' (заменяем '4' на третьей позиции на '-')
    """
    fixed = []
    for s in texts:
        # если строка вида '11429-2025' (две цифры, '4', две цифры, '-', 4 цифры)
        if re.fullmatch(r"\d{2}4\d{2}-\d{4}", s):
            s = s[:2] + "-" + s[3:]
        fixed.append(s)
    return fixed


def parse_date_from_texts(texts: List[str], location: Optional[Location] = None) -> Optional[date]:
    # спец-обработка для VERH_TULOMA
    if location == Location.VERH_TULOMA:
        texts = fix_verh_tuloma_date_strings(texts)

    full = " ".join(texts)
    matches = re.findall(DATE_PATTERN, full)

    for m in matches:
        cand = clean_date_candidate(m)
        for fmt in DATE_FORMATS:
            try:
                return datetime.strptime(cand, fmt).date()
            except ValueError:
                continue
    return None


def parse_time_from_texts(texts: List[str]) -> Optional[time]:
    full = " ".join(texts)
    matches = re.findall(TIME_PATTERN, full)

    candidates: List[str] = []
    if matches:
        candidates.extend(matches)
    # всегда дополнительно пробуем всю строку целиком —
    # это как раз ловит случаи '1940:34', '19:4034', '194034'
    if full:
        candidates.append(full)

    for m in candidates:
        cand = clean_time_candidate(m)
        for fmt in TIME_FORMATS:
            try:
                return datetime.strptime(cand, fmt).time()
            except ValueError:
                continue
    return None


def recognize_datetime_for_image(
    reader: easyocr.Reader,
    image_path: Path,
    location_name: str,
    save_preprocessed: bool = False,
) -> Tuple[Optional[datetime], List[str], List[str]]:
    loc = location_from_name(location_name)

    date_crop, time_crop = get_date_time_crops(image_path, location_name)
    date_texts = ocr_crop(
        reader,
        date_crop,
        save_preprocessed=save_preprocessed,
        image_path=image_path,
        location_name=location_name,
        kind="date",
    )
    time_texts = ocr_crop(
        reader,
        time_crop,
        save_preprocessed=save_preprocessed,
        image_path=image_path,
        location_name=location_name,
        kind="time",
    )

    d = parse_date_from_texts(date_texts, loc)
    t = parse_time_from_texts(time_texts)

    if d and t:
        return datetime.combine(d, t), date_texts, time_texts
    elif d:
        return datetime(d.year, d.month, d.day), date_texts, time_texts
    else:
        return None, date_texts, time_texts


# ---------- Работа с файлами ----------

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_images_in_folder(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    return files


# ---------- Прогон по ВСЕМ картинкам во всех папках ----------

def test_run(save_preprocessed: bool = False):
    base = Path("img")

    tests = [
        ("gora", "gora"),
        ("kent", "kent"),
        ("kilp", "kilp"),
        ("kola", "kola"),
        ("lapl", "lapl"),
        ("park", "park"),
        ("pushnoi", "pushnoi"),
        ("tuloma", "tuloma"),
        ("verh-tuloma", "verh-tuloma"),
    ]

    reader = easyocr.Reader(["en","ru"])  # при необходимости добавь "ru"

    for folder_name, loc_name in tests:
        folder = base / folder_name
        images = get_images_in_folder(folder)

        if not images:
            print(f"[{loc_name}] Нет картинок в папке {folder}")
            print("-" * 60)
            continue

        loc = location_from_name(loc_name)

        print(f"=== Локация: {loc_name} | Папка: {folder} ===")
        for img_path in images:
            dt, date_texts, time_texts = recognize_datetime_for_image(
                reader, img_path, loc_name, save_preprocessed=save_preprocessed
            )

            print(f"Файл: {img_path.name}")
            print(f"  date OCR: {date_texts}")
            print(f"  time OCR: {time_texts}")

            # отдельно проверяем, удалось ли распарсить дату и время
            d_ok = parse_date_from_texts(date_texts, loc) is not None
            t_ok = parse_time_from_texts(time_texts) is not None

            if d_ok and t_ok and dt is not None:
                print("  parsed:", dt.strftime("%d.%m.%Y %H.%M.%S"))
            else:
                print("  parsed: не удалось распознать дату и/или время")
                # сохраняем проблемное изображение и кропы
                save_failed_image_and_crops(img_path, loc_name, dt, date_texts, time_texts)

            print("-" * 30)
        print("=" * 60)


if __name__ == "__main__":
    # Поставь True, чтобы сохранять препроцессинг в debug_preprocessed/
    test_run(save_preprocessed=True)
