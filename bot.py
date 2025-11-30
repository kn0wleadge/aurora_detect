import asyncio
import re
from io import BytesIO
from dataclasses import dataclass
from datetime import datetime
import logging

import cv2
import numpy as np
import pytesseract
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart, Command
from aiogram.types import Message, BufferedInputFile

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

BOT_TOKEN = "8487458704:AAGwGyhuyqMBNgyzm2JGjE6sxctu68E6hBI"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class AuroraDetectorConfig:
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
    def __init__(self, config: AuroraDetectorConfig = None):
        self.cfg = config or AuroraDetectorConfig()

    def _resize_keep_aspect(self, img):
        h, w = img.shape[:2]
        max_dim = max(h, w)
        if max_dim <= self.cfg.max_size:
            return img
        scale = self.cfg.max_size / max_dim
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _preprocess(self, img_bgr):
        img = self._resize_keep_aspect(img_bgr)
        return cv2.GaussianBlur(img, (3, 3), 0)

    def _mask_green_aurora(self, img_bgr):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        h_min = int(self.cfg.green_h_min)
        h_max = int(self.cfg.green_h_max)
        s_min = int(self.cfg.green_s_min)
        v_min = int(self.cfg.green_v_min)

        lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
        upper = np.array([h_max, 255, 255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower, upper)

        kernel = np.ones(
            (self.cfg.morph_kernel_size, self.cfg.morph_kernel_size),
            np.uint8,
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

    def _analyze_mask(self, mask):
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

    def detect_aurora(self, img_bgr):
        img = self._preprocess(img_bgr)
        mask = self._mask_green_aurora(img)
        has_aurora, stats = self._analyze_mask(mask)
        return has_aurora, stats, img, mask


def read_timestamp_from_image(img_bgr):
    h, w = img_bgr.shape[:2]

    roi = img_bgr[0 : int(0.14 * h), 0 : int(0.55 * w)]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, th = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    th_inv = cv2.bitwise_not(th)

    config = r"--psm 7 -c tessedit_char_whitelist=0123456789:- "

    text1 = pytesseract.image_to_string(th, config=config)
    text2 = pytesseract.image_to_string(th_inv, config=config)

    def score_digits(s):
        return sum(c.isdigit() for c in s)

    raw_text = text1 if score_digits(text1) >= score_digits(text2) else text2
    raw_text = raw_text.strip()

    match = re.search(r"(\d{2}-\d{2}-\d{4})\s*(\d{2}:\d{2}:\d{2})", raw_text)
    if not match:
        logger.info("Дата/время не распознаны, сырой текст: %r", raw_text)
        return None, raw_text

    date_part = match.group(1)
    time_part = match.group(2)
    normalized_text = f"{date_part} {time_part}"

    try:
        dt = datetime.strptime(normalized_text, "%d-%m-%Y %H:%M:%S")
    except ValueError:
        logger.warning("Не удалось привести дату/время к формату: %r", normalized_text)
        dt = None

    logger.info("Распознаны дата/время: %s, сырой текст: %r", normalized_text, raw_text)
    return dt, normalized_text


bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
detector = AuroraDetector()


@dp.message(CommandStart())
async def cmd_start(message: Message):
    logger.info(
        "Команда /start от пользователя %s (%s)",
        message.from_user.id if message.from_user else "unknown",
        message.from_user.username if message.from_user else "no-username",
    )
    text = "Привет! Пришли фото, я попробую найти на нём северное сияние."
    await message.answer(text)


@dp.message(Command("help"))
async def cmd_help(message: Message):
    logger.info(
        "Команда /help от пользователя %s (%s)",
        message.from_user.id if message.from_user else "unknown",
        message.from_user.username if message.from_user else "no-username",
    )
    await cmd_start(message)


@dp.message(F.photo)
async def handle_photo(message: Message):
    user_id = message.from_user.id if message.from_user else "unknown"
    username = message.from_user.username if message.from_user else "no-username"
    logger.info("Получено фото от пользователя %s (%s)", user_id, username)

    photo = message.photo[-1]
    logger.info("Размер фото: file_id=%s, width=%s, height=%s", photo.file_id, photo.width, photo.height)

    bio = BytesIO()
    await bot.download(photo, destination=bio)
    bio.seek(0)

    file_bytes = np.frombuffer(bio.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        logger.error("Не удалось декодировать изображение от пользователя %s", user_id)
        await message.answer("Не удалось прочитать изображение 😔")
        return

    dt, ts_text = read_timestamp_from_image(img)

    has_aurora, info, img_proc, mask = detector.detect_aurora(img)

    logger.info(
        "Результат детекции для пользователя %s: aurora=%s, total_green_ratio=%.6f, max_component_ratio=%.6f, aspect=%.3f",
        user_id,
        has_aurora,
        info["total_green_ratio"],
        info["max_component_ratio"],
        info["max_component_aspect_ratio"],
    )

    if dt is not None:
        date_str = dt.strftime("%d-%m-%Y")
        time_str = dt.strftime("%H:%M:%S")
        dt_lines = [f"Дата кадра: {date_str}", f"Время кадра: {time_str}"]
    else:
        dt_lines = ["Дата/время кадра: не удалось надёжно распознать"]

    aurora_str = "ЕСТЬ ✅" if has_aurora else "НЕТ ❌"

    text_lines = [
        *dt_lines,
        f"Распознанный текст: '{ts_text}'",
        "",
        f"Северное сияние: {aurora_str}",
        "",
        "Диагностика:",
        f"  Доля зелёных пикселей: {info['total_green_ratio']:.4f}",
        f"  Крупнейшая компонента, доля: {info['max_component_ratio']:.4f}",
        f"  Вытянутость компоненты: {info['max_component_aspect_ratio']:.2f}",
    ]
    result_text = "\n".join(text_lines)

    _, mask_png = cv2.imencode(".png", mask)
    mask_bytes = mask_png.tobytes()
    mask_file = BufferedInputFile(mask_bytes, filename="mask.png")

    await message.answer(result_text)
    await message.answer_photo(mask_file, caption="Маска предполагаемой авроры")


@dp.message()
async def handle_other(message: Message):
    user_id = message.from_user.id if message.from_user else "unknown"
    username = message.from_user.username if message.from_user else "no-username"
    logger.info(
        "Текстовое сообщение без фото от пользователя %s (%s): %r",
        user_id,
        username,
        message.text,
    )
    await message.answer("Пришли, пожалуйста, фото с камеры :)")


async def main():
    logger.info("Запуск бота")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Бот остановлен вручную")
