#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Вычислительный эксперимент к курсовой работе по дисциплине
«Обработка цифровых изображений» (осень 2026).

Тема:
    Детекция и декодирование искажённых QR-кодов:
    сравнение классического алгоритма OpenCV (QRCodeDetector)
    и нейросетевого пайплайна WeChatQRCode (CNN SSD + CNN SR + ZXing).

Совместимость:
    - Полная поддержка OpenCV 5.x (ONNX-модели detect.onnx, sr.onnx) и
      OpenCV 4.x (Caffe-модели detect.prototxt/caffemodel, sr.prototxt/caffemodel).
    - Автоматическая загрузка моделей через CDN jsDelivr / GitHub Raw,
      а также подхват вручную скачанных файлов из models/wechat_qrcode/ или корня.
    - Внешняя валидация на реальных фото ZXing Blackbox (qrcode-2/3/4/6) +
      1D/2D синтетические стресс-тесты с 95% ДИ Уилсона и Median+IQR Latency.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import qrcode


# =============================================================================
# 1. КОНФИГУРАЦИЯ ЭКСПЕРИМЕНТА
# =============================================================================

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "wechat_qrcode"
REALWORLD_DIR = DATA_DIR / "realworld_zxing"
SYNTH_PREVIEW_DIR = DATA_DIR / "synthetic_samples"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"

OPENCV_MAJOR = int(cv2.__version__.split(".")[0])

# Параметры синтетической выборки
N_SYNTH_CODES = 40          # Кол-во уникальных QR-кодов на каждый уровень 1D-искажений
N_GRID_CODES = 15           # Кол-во QR-кодов на каждую ячейку 2D-карты (Blur x Perspective)
CANVAS_SIZE = 512           # Размер синтетического изображения (512x512 RGB uint8)
QR_DISPLAY_SIZE = 280       # Размер QR-кода (включая quiet zone) на холсте

# Сетки управляемых факторов (1D)
BLUR_KERNELS = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
PERSPECTIVE_ANGLES = [0, 10, 20, 30, 40, 45, 50, 55, 60, 65]
CONTRAST_ALPHAS = [1.0, 0.75, 0.55, 0.40, 0.30, 0.22, 0.16, 0.12, 0.08]
NOISE_SIGMA = 12.0          # СКО аддитивного шума матрицы при падении контраста (alpha < 1.0)

# Сетка комбинированного 2D-эксперимента (Blur x Perspective)
GRID_BLUR = [1, 5, 9, 13, 17]
GRID_ANGLES = [0, 20, 35, 45, 55]

# Модели для OpenCV >= 5.0 (ONNX) и OpenCV < 5.0 (Caffe)
ONNX_MODEL_FILES = ["detect.onnx", "sr.onnx"]
ONNX_MIRROR_TEMPLATES = [
    "https://cdn.jsdelivr.net/gh/PPKunOfficial/wechat-qrcode-wasm@main/models/{fname}",
    "https://cdn.jsdelivr.net/gh/opencv/opencv_extra@5.x/testdata/dnn/wechat_2021-01/{fname}",
    "https://raw.githubusercontent.com/PPKunOfficial/wechat-qrcode-wasm/main/models/{fname}",
    "https://raw.githubusercontent.com/opencv/opencv_extra/5.x/testdata/dnn/wechat_2021-01/{fname}",
]

CAFFE_MODEL_FILES = ["detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel"]
CAFFE_MIRROR_TEMPLATES = [
    "https://cdn.jsdelivr.net/gh/WeChatCV/opencv_3rdparty@wechat_qrcode/{fname}",
    "https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode/{fname}",
]

# Внешняя реальная выборка: официальный ZXing Blackbox (4 категории сложности)
ZXING_SUITES = [
    ("qrcode-2", "Стандартные реальные фото (камера/экран)", 4),
    ("qrcode-3", "Средняя сложность (тени, свет, смаз)", 4),
    ("qrcode-4", "Сложные условия (перспектива, изгиб, блики)", 4),
    ("qrcode-6", "Повороты и сложные ракурсы", 4),
]

# Стиль графиков (академический минимализм)
COLOR_OPENCV = "#1B5E9E"    # Глубокий синий — классический OpenCV
COLOR_WECHAT = "#D95F02"    # Насыщенный терракотовый — нейросеть WeChatQRCode
COLOR_OK = "#2A9D8F"
COLOR_WARN = "#E9C46A"
COLOR_FAIL = "#C0392B"


# =============================================================================
# 2. ВСПОМОГАТЕЛЬНЫЕ УТИЛИТЫ (WINDOWS UNICODE SAFE, ЗАГРУЗКА, СТАТИСТИКА)
# =============================================================================

def imread_unicode(path: Path) -> Optional[np.ndarray]:
    """Безопасное чтение изображений OpenCV даже при кириллице в пути на Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    """Безопасная запись изображений OpenCV с поддержкой Unicode-путей."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def is_valid_non_html_file(path: Path, min_bytes: int = 200) -> bool:
    """Проверяет, что файл существует, не пустой и не является HTML-страницей ошибки."""
    if not path.exists() or not path.is_file():
        return False
    if path.stat().st_size < min_bytes:
        return False
    try:
        head = path.read_bytes()[:64].lstrip().lower()
        if head.startswith(b"<!doctype") or head.startswith(b"<html"):
            return False
    except Exception:
        return False
    return True


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """95% доверительный интервал Уилсона (Wilson score interval) для биномиальной доли."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def polygon_iou(poly_a: Optional[np.ndarray], poly_b: Optional[np.ndarray], shape_hw: Tuple[int, int]) -> float:
    """Точный полигональный IoU через растеризацию выпуклых оболочек."""
    if poly_a is None or poly_b is None:
        return 0.0
    try:
        h, w = shape_hw
        scale = 0.5 if max(h, w) > 800 else 1.0
        mh, mw = max(16, int(h * scale)), max(16, int(w * scale))

        pa = np.asarray(poly_a, dtype=np.float32).reshape(-1, 2) * scale
        pb = np.asarray(poly_b, dtype=np.float32).reshape(-1, 2) * scale
        if len(pa) < 3 or len(pb) < 3:
            return 0.0

        ha = cv2.convexHull(pa.astype(np.int32))
        hb = cv2.convexHull(pb.astype(np.int32))

        ma = np.zeros((mh, mw), dtype=np.uint8)
        mb = np.zeros((mh, mw), dtype=np.uint8)
        cv2.fillConvexPoly(ma, ha, 1)
        cv2.fillConvexPoly(mb, hb, 1)

        inter = int(np.logical_and(ma, mb).sum())
        union = int(np.logical_or(ma, mb).sum())
        return float(inter / union) if union > 0 else 0.0
    except Exception:
        return 0.0


def _build_openers() -> List[Tuple[str, urllib.request.OpenerDirector]]:
    """Создаёт 2 режима соединения: системный и прямой (обход прокси)."""
    ctx = ssl.create_default_context()
    https_handler = urllib.request.HTTPSHandler(context=ctx)
    opener_sys = urllib.request.build_opener(https_handler)
    opener_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}), https_handler)
    return [("system", opener_sys), ("direct", opener_direct)]


def download_fast(
    urls: List[str],
    dest: Path,
    min_bytes: int = 200,
    timeout: int = 12,
    show_progress: bool = False,
) -> bool:
    """Быстрая загрузка с коротким таймаутом. Никогда не удаляет существующий dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    openers = _build_openers()

    for url in urls:
        for mode_name, opener in openers:
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) QR-DIP/4.0",
                        "Accept": "*/*",
                    },
                )
                with opener.open(req, timeout=timeout) as resp:
                    total_hdr = resp.headers.get("Content-Length")
                    total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
                    downloaded = 0
                    with open(tmp_path, "wb") as f_out:
                        while True:
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            f_out.write(chunk)
                            downloaded += len(chunk)
                            if show_progress and total_bytes > 500_000:
                                pct = min(100.0, downloaded * 100.0 / total_bytes)
                                print(
                                    f"\r    -> {dest.name} [{mode_name}]: "
                                    f"{downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} МБ ({pct:.0f}%)",
                                    end="",
                                    flush=True,
                                )
                if show_progress and total_bytes > 500_000:
                    print()

                if is_valid_non_html_file(tmp_path, min_bytes=min_bytes):
                    tmp_path.replace(dest)
                    return True
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                if show_progress:
                    print()
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
    return False


def fetch_json_fast(url: str, timeout: int = 8) -> Optional[object]:
    """Быстрая загрузка JSON с коротким таймаутом."""
    for _, opener in _build_openers():
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "QR-DIP/4.0",
                    "Accept": "application/vnd.github.v3+json",
                },
            )
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
    return None


def print_banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")


def print_table(headers: List[str], rows: List[List[str]]) -> None:
    """Аккуратный вывод таблицы в консоль."""
    widths = [len(h) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(str(val)))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*[str(x) for x in r]))
    print(sep)


# =============================================================================
# 3. ЗАГРУЗКА МОДЕЛЕЙ WECHATQRCODE (OPENCV 5 ONNX И OPENCV 4 CAFFE)
# =============================================================================

def ensure_wechat_models() -> Tuple[Path, str]:
    """
    Подготавливает веса WeChatQRCode под установленную версию OpenCV:
      - OpenCV >= 5.0: ONNX-модели (detect.onnx, sr.onnx)
      - OpenCV < 5.0:  Caffe-модели (detect.prototxt, detect.caffemodel, sr.prototxt, sr.caffemodel)
    Возвращает (путь_к_папке_моделей, формат 'onnx'|'caffe').
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if OPENCV_MAJOR >= 5:
        fmt = "onnx"
        files = ONNX_MODEL_FILES
        mirrors = ONNX_MIRROR_TEMPLATES
    else:
        fmt = "caffe"
        files = CAFFE_MODEL_FILES
        mirrors = CAFFE_MIRROR_TEMPLATES

    print(f"  Режим моделей для OpenCV {cv2.__version__}: {fmt.upper()}")
    for fname in files:
        fpath = MODELS_DIR / fname
        alt_root = BASE_DIR / fname

        if not is_valid_non_html_file(fpath, min_bytes=200) and is_valid_non_html_file(alt_root, min_bytes=200):
            shutil.copy2(alt_root, fpath)

        if is_valid_non_html_file(fpath, min_bytes=200):
            print(f"  [OK] {fname} найден ({fpath.stat().st_size / 1e6:.2f} МБ)")
            continue

        urls = [tmpl.format(fname=fname) for tmpl in mirrors]
        print(f"  [Скачивание] {fname}...")
        ok = download_fast(
            urls=urls,
            dest=fpath,
            min_bytes=200,
            timeout=15,
            show_progress=True,
        )
        if not ok:
            raise RuntimeError(
                f"Не удалось автоматически скачать {fname}.\n"
                f"Скачайте файл в браузере по ссылке:\n"
                f"  {urls[0]}\n"
                f"и положите его в папку: {MODELS_DIR}"
            )
        print(f"  [OK] {fname} загружен ({fpath.stat().st_size / 1e6:.2f} МБ)")

    # OpenCV C++ на Windows может не открыть модели по пути с кириллицей
    try:
        str(MODELS_DIR).encode("ascii")
        return MODELS_DIR, fmt
    except UnicodeEncodeError:
        ascii_dir = Path(tempfile.gettempdir()) / f"wechat_qrcode_models_{fmt}_ascii"
        ascii_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            shutil.copy2(MODELS_DIR / fname, ascii_dir / fname)
        return ascii_dir, fmt


@dataclass
class EvalResult:
    detected: bool
    decoded_exact: bool
    decoded_text: str
    outcome: str           # 'Decoded', 'Detected_Only', 'Missed', 'Wrong_Decode'
    iou: float
    latency_ms: float
    polygon: Optional[np.ndarray]


class QRBenchmarkDetectors:
    """Обёртка над двумя сравниваемыми подходами + Stage-1 пробинг SSD CNN для WeChat."""

    def __init__(self, model_dir: Path, model_fmt: str):
        if not hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
            raise RuntimeError(
                "Модуль cv2.wechat_qrcode_WeChatQRCode не найден!\n"
                "Установите opencv-contrib-python."
            )

        self.opencv_det = cv2.QRCodeDetector()
        self.model_fmt = model_fmt
        self.wechat_ssd_net = None
        self.ssd_channels = 1
        self.ssd_input_size = (300, 300)

        if model_fmt == "onnx":
            det_onnx = str(model_dir / "detect.onnx")
            sr_onnx = str(model_dir / "sr.onnx")
            self.wechat_det = cv2.wechat_qrcode_WeChatQRCode(det_onnx, sr_onnx)
            try:
                self.wechat_ssd_net = cv2.dnn.readNetFromONNX(det_onnx)
            except Exception:
                self.wechat_ssd_net = None
        else:
            det_proto = str(model_dir / "detect.prototxt")
            det_model = str(model_dir / "detect.caffemodel")
            sr_proto = str(model_dir / "sr.prototxt")
            sr_model = str(model_dir / "sr.caffemodel")
            self.wechat_det = cv2.wechat_qrcode_WeChatQRCode(det_proto, det_model, sr_proto, sr_model)
            try:
                proto_txt = Path(det_proto).read_text(encoding="utf-8", errors="ignore")
                dims = re.findall(r"dim:\s*(\d+)", proto_txt)
                if len(dims) >= 2:
                    self.ssd_channels = int(dims[1])
                self.wechat_ssd_net = cv2.dnn.readNetFromCaffe(det_proto, det_model)
            except Exception:
                self.wechat_ssd_net = None

        # Прогрев обоих алгоритмов (warm-up)
        dummy = np.full((256, 256, 3), 255, dtype=np.uint8)
        for _ in range(3):
            self.opencv_det.detectAndDecode(dummy)
            self.wechat_det.detectAndDecode(dummy)

    def _probe_wechat_ssd(self, img: np.ndarray, conf_thresh: float = 0.25) -> Optional[np.ndarray]:
        """Прямой прогон Stage-1 SSD CNN при отказе декодера (разделение Localization vs Decoding)."""
        if self.wechat_ssd_net is None:
            return None
        h, w = img.shape[:2]
        inp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if self.ssd_channels == 1 else img

        for sz in (self.ssd_input_size, (384, 384), (300, 300)):
            try:
                blob = cv2.dnn.blobFromImage(inp, 1.0 / 255.0, sz, (0, 0, 0), swapRB=False, crop=False)
                self.wechat_ssd_net.setInput(blob)
                out = self.wechat_ssd_net.forward()
                self.ssd_input_size = sz
                if out is None or out.ndim < 4 or out.shape[2] == 0:
                    return None
                best_conf = 0.0
                best_poly = None
                for i in range(out.shape[2]):
                    conf = float(out[0, 0, i, 2])
                    if conf >= conf_thresh and conf > best_conf:
                        x1 = np.clip(out[0, 0, i, 3] * w, 0, w - 1)
                        y1 = np.clip(out[0, 0, i, 4] * h, 0, h - 1)
                        x2 = np.clip(out[0, 0, i, 5] * w, 0, w - 1)
                        y2 = np.clip(out[0, 0, i, 6] * h, 0, h - 1)
                        if (x2 - x1) > 8 and (y2 - y1) > 8:
                            best_conf = conf
                            best_poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                return best_poly
            except Exception:
                continue
        return None

    def eval_opencv(self, img: np.ndarray, gt_text: str, gt_poly: Optional[np.ndarray] = None) -> EvalResult:
        t0 = time.perf_counter()
        text = ""
        poly = None
        detected = False
        try:
            retval, points, _ = self.opencv_det.detectAndDecode(img)
            text = (retval or "").strip()
            if points is not None and points.size >= 8:
                poly = points.reshape(-1, 2)[:4].astype(np.float32)
                detected = True
            else:
                ok_det, det_pts = self.opencv_det.detect(img)
                if ok_det and det_pts is not None and det_pts.size >= 8:
                    poly = det_pts.reshape(-1, 2)[:4].astype(np.float32)
                    detected = True
        except cv2.error:
            pass
        latency_ms = (time.perf_counter() - t0) * 1000.0

        iou = polygon_iou(poly, gt_poly, img.shape[:2]) if (poly is not None and gt_poly is not None) else 0.0
        gt_clean = gt_text.strip()
        decoded_exact = (text == gt_clean) and (gt_clean != "")

        if decoded_exact:
            outcome = "Decoded"
            detected = True
        elif text != "":
            outcome = "Wrong_Decode"
            detected = True
        elif detected and (gt_poly is None or iou >= 0.25):
            outcome = "Detected_Only"
        else:
            outcome = "Missed"
            detected = False

        return EvalResult(detected, decoded_exact, text, outcome, iou, latency_ms, poly)

    def eval_wechat(self, img: np.ndarray, gt_text: str, gt_poly: Optional[np.ndarray] = None) -> EvalResult:
        t0 = time.perf_counter()
        texts: Tuple[str, ...] = ()
        points_list: Tuple[np.ndarray, ...] = ()
        try:
            texts, points_list = self.wechat_det.detectAndDecode(img)
        except cv2.error:
            pass
        latency_ms = (time.perf_counter() - t0) * 1000.0

        gt_clean = gt_text.strip()
        matched_idx = -1
        for idx, t in enumerate(texts):
            if (t or "").strip() == gt_clean and gt_clean != "":
                matched_idx = idx
                break

        poly = None
        if matched_idx >= 0:
            if matched_idx < len(points_list):
                poly = np.asarray(points_list[matched_idx], dtype=np.float32).reshape(-1, 2)[:4]
            iou = polygon_iou(poly, gt_poly, img.shape[:2]) if (poly is not None and gt_poly is not None) else 0.0
            return EvalResult(True, True, gt_clean, "Decoded", iou, latency_ms, poly)

        non_empty = [(i, (t or "").strip()) for i, t in enumerate(texts) if (t or "").strip()]
        if non_empty:
            idx, txt = non_empty[0]
            if idx < len(points_list):
                poly = np.asarray(points_list[idx], dtype=np.float32).reshape(-1, 2)[:4]
            iou = polygon_iou(poly, gt_poly, img.shape[:2]) if (poly is not None and gt_poly is not None) else 0.0
            return EvalResult(True, False, txt, "Wrong_Decode", iou, latency_ms, poly)

        ssd_poly = self._probe_wechat_ssd(img)
        iou = polygon_iou(ssd_poly, gt_poly, img.shape[:2]) if (ssd_poly is not None and gt_poly is not None) else 0.0
        if ssd_poly is not None and (gt_poly is None or iou >= 0.25):
            return EvalResult(True, False, "", "Detected_Only", iou, latency_ms, ssd_poly)

        return EvalResult(False, False, "", "Missed", 0.0, latency_ms, None)


# =============================================================================
# 4. ЗАГРУЗКА РЕАЛЬНОГО ВНЕШНЕГО ДАТАСЕТА (ZXING BLACKBOX)
# =============================================================================

def fetch_zxing_realworld_dataset() -> List[Dict]:
    """
    Скачивает стратифицированную выборку из 16 реальных фотографий QR-кодов
    и их официальную текстовую разметку (.txt) из репозитория zxing/zxing.
    """
    REALWORLD_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = REALWORLD_DIR / "manifest.json"
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid = [item for item in cached if (REALWORLD_DIR / item["rel_path"]).exists()]
        if len(valid) >= 12:
            print(f"  [Кэш] Найдено {len(valid)} реальных фото ZXing в {REALWORLD_DIR}")
            return valid

    repos = [
        ("zxing/zxing", "master", "core/src/test/resources/blackbox"),
        ("zxing-cpp/zxing-cpp", "master", "test/samples"),
    ]
    records: List[Dict] = []

    for suite, desc, limit in ZXING_SUITES:
        suite_dir = REALWORLD_DIR / suite
        suite_dir.mkdir(parents=True, exist_ok=True)
        suite_items = []

        for repo, branch, prefix in repos:
            api_url = f"https://api.github.com/repos/{repo}/contents/{prefix}/{suite}?ref={branch}"
            listing = fetch_json_fast(api_url, timeout=8)
            if not isinstance(listing, list):
                net_failures = 0
                for num in range(1, 13):
                    if len(suite_items) >= limit or net_failures >= 3:
                        break
                    stem = str(num)
                    txt_dest = suite_dir / f"{stem}.txt"
                    txt_urls = [
                        f"https://cdn.jsdelivr.net/gh/{repo}@{branch}/{prefix}/{suite}/{stem}.txt",
                    ]
                    if not download_fast(txt_urls, txt_dest, min_bytes=2, timeout=6):
                        net_failures += 1
                        continue
                    net_failures = 0
                    for ext in (".png", ".jpg"):
                        img_dest = suite_dir / f"{stem}{ext}"
                        img_urls = [
                            f"https://cdn.jsdelivr.net/gh/{repo}@{branch}/{prefix}/{suite}/{stem}{ext}",
                        ]
                        if download_fast(img_urls, img_dest, min_bytes=500, timeout=8):
                            img = imread_unicode(img_dest)
                            if img is not None:
                                gt_text = txt_dest.read_bytes().decode("utf-8", errors="ignore").strip()
                                if gt_text:
                                    h, w = img.shape[:2]
                                    c = img.shape[2] if img.ndim == 3 else 1
                                    suite_items.append({
                                        "id": f"{suite}/{stem}{ext}",
                                        "suite": suite,
                                        "suite_desc": desc,
                                        "rel_path": f"{suite}/{stem}{ext}",
                                        "gt_text": gt_text,
                                        "width": int(w),
                                        "height": int(h),
                                        "channels": int(c),
                                        "dtype": str(img.dtype),
                                        "source_url": img_urls[0],
                                    })
                                    break
                if suite_items:
                    print(f"  [ZXing CDN] {suite}: загружено {len(suite_items)} реальных фото ({repo})")
                    records.extend(suite_items)
                    break
                continue

            files_by_name = {f["name"]: f for f in listing if f.get("type") == "file"}
            pairs = []
            for fname, meta in sorted(files_by_name.items()):
                ext = Path(fname).suffix.lower()
                if ext not in {".png", ".jpg", ".jpeg"}:
                    continue
                if meta.get("size", 0) > 6_000_000:
                    continue
                stem = Path(fname).stem
                txt_name = f"{stem}.txt"
                if txt_name in files_by_name:
                    pairs.append((meta, files_by_name[txt_name]))

            if not pairs:
                continue

            idxs = np.linspace(0, len(pairs) - 1, min(limit, len(pairs)), dtype=int)
            seen = set()
            for idx in idxs:
                if int(idx) in seen:
                    continue
                seen.add(int(idx))
                img_meta, txt_meta = pairs[int(idx)]
                img_dest = suite_dir / img_meta["name"]
                txt_dest = suite_dir / txt_meta["name"]

                img_urls = [
                    f"https://cdn.jsdelivr.net/gh/{repo}@{branch}/{prefix}/{suite}/{img_meta['name']}",
                    img_meta["download_url"],
                ]
                txt_urls = [
                    f"https://cdn.jsdelivr.net/gh/{repo}@{branch}/{prefix}/{suite}/{txt_meta['name']}",
                    txt_meta["download_url"],
                ]
                ok_i = download_fast(img_urls, img_dest, min_bytes=500, timeout=10)
                ok_t = download_fast(txt_urls, txt_dest, min_bytes=2, timeout=8)
                if not (ok_i and ok_t):
                    continue

                img = imread_unicode(img_dest)
                if img is None:
                    continue

                gt_raw = txt_dest.read_bytes()
                try:
                    gt_text = gt_raw.decode("utf-8").strip()
                except UnicodeDecodeError:
                    gt_text = gt_raw.decode("latin-1", errors="ignore").strip()

                if not gt_text:
                    continue

                h, w = img.shape[:2]
                c = img.shape[2] if img.ndim == 3 else 1
                suite_items.append({
                    "id": f"{suite}/{img_meta['name']}",
                    "suite": suite,
                    "suite_desc": desc,
                    "rel_path": f"{suite}/{img_meta['name']}",
                    "gt_text": gt_text,
                    "width": int(w),
                    "height": int(h),
                    "channels": int(c),
                    "dtype": str(img.dtype),
                    "source_url": img_urls[0],
                })

            if suite_items:
                print(f"  [ZXing] {suite}: загружено {len(suite_items)} реальных фото ({repo})")
                records.extend(suite_items)
                break

    if records:
        manifest_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print("  [Предупреждение] Внешние фото ZXing недоступны по сети; продолжаем с синтетическим набором.")
    return records


# =============================================================================
# 5. СИНТЕТИЧЕСКИЙ ГЕНЕРАТОР QR-КОДОВ И МОДЕЛИ ИСКАЖЕНИЙ
# =============================================================================

def generate_synthetic_base_dataset(n_codes: int, seed: int = SEED) -> List[Dict]:
    """
    Генерирует N уникальных QR-кодов (реалистичные payload'ы: СБП/ОФД/логистика/URL)
    с фиксированной коррекцией ошибок ECC=M и точными координатами углов QR-матрицы.
    """
    rng = np.random.default_rng(seed)
    SYNTH_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    samples = []

    templates = [
        "https://qr.nspk.ru/AD1000{id:04d}K8L2?type=02&bank=100000000111&sum={sum}&cur=RUB",
        "t=20261215T14{m:02d}&s={rub}.{kop:02d}&fn=7281440500{id:06d}&i={doc}&fp=314159{id:04d}&n=1",
        "WB-PVZ-NSK-AKADEM-{id:04d}|BOX-{box:05d}|SLOT-{slot:02d}",
        "https://nsu.ru/fit/dip2026/sample/{id:04d}/token-{tok:06x}",
    ]

    for i in range(n_codes):
        tmpl = templates[i % len(templates)]
        payload = tmpl.format(
            id=i + 1,
            sum=int(rng.integers(15000, 950000)),
            m=int(rng.integers(10, 59)),
            rub=int(rng.integers(120, 8900)),
            kop=int(rng.integers(0, 99)),
            doc=int(rng.integers(1000, 99999)),
            box=int(rng.integers(10000, 99999)),
            slot=int(rng.integers(1, 48)),
            tok=int(rng.integers(0x100000, 0xFFFFFF)),
        )

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=8,
            border=4,
        )
        qr.add_data(payload)
        qr.make(fit=True)
        pil_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        qr_np = np.array(pil_img, dtype=np.uint8)

        modules = qr.modules_count
        total_modules = modules + 8  # border=4 с каждой стороны
        qr_resized = cv2.resize(qr_np, (QR_DISPLAY_SIZE, QR_DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)

        canvas = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), 242, dtype=np.uint8)
        off = (CANVAS_SIZE - QR_DISPLAY_SIZE) // 2
        canvas[off : off + QR_DISPLAY_SIZE, off : off + QR_DISPLAY_SIZE] = qr_resized

        qz_px = QR_DISPLAY_SIZE * (4.0 / total_modules)
        x0, y0 = off + qz_px, off + qz_px
        x1, y1 = off + QR_DISPLAY_SIZE - qz_px, off + QR_DISPLAY_SIZE - qz_px
        gt_poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

        samples.append({
            "sample_id": i,
            "payload": payload,
            "version": int(qr.version),
            "image": canvas,
            "gt_poly": gt_poly,
            "blur_angle": float(rng.uniform(0.0, 180.0)),
            "tilt_sign": float(rng.choice([-1.0, 1.0])),
        })

    for idx in range(min(3, len(samples))):
        imwrite_unicode(SYNTH_PREVIEW_DIR / f"base_qr_{idx:02d}.png", samples[idx]["image"])

    return samples


def apply_motion_blur(img: np.ndarray, kernel_size: int, angle_deg: float) -> np.ndarray:
    """Линейный смаз движения (PSF) длины kernel_size под произвольным углом angle_deg."""
    if kernel_size <= 1:
        return img.copy()
    k = int(kernel_size)
    psf = np.zeros((k, k), dtype=np.float32)
    psf[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    psf = cv2.warpAffine(psf, M, (k, k))
    s = float(psf.sum())
    if s > 0:
        psf /= s
    return cv2.filter2D(img, -1, psf, borderType=cv2.BORDER_REPLICATE)


def apply_perspective_3d(
    img: np.ndarray,
    gt_poly: np.ndarray,
    angle_deg: float,
    sign: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Физически корректная 3D-перспектива (модель pinhole-камеры)."""
    if abs(angle_deg) < 1e-3:
        return img.copy(), gt_poly.copy()

    h, w = img.shape[:2]
    f = 620.0
    dz = 620.0

    ry = math.radians(angle_deg * sign)
    rx = math.radians(angle_deg * 0.22 * sign)

    Ry = np.array([
        [math.cos(ry), 0, math.sin(ry)],
        [0, 1, 0],
        [-math.sin(ry), 0, math.cos(ry)],
    ], dtype=np.float64)
    Rx = np.array([
        [1, 0, 0],
        [0, math.cos(rx), -math.sin(rx)],
        [0, math.sin(rx), math.cos(rx)],
    ], dtype=np.float64)
    R = Rx @ Ry

    src_2d = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    src_3d = np.array([
        [-w / 2, -h / 2, 0],
        [w / 2, -h / 2, 0],
        [w / 2, h / 2, 0],
        [-w / 2, h / 2, 0],
    ], dtype=np.float64)

    dst_2d = []
    for p in src_3d:
        pr = R @ p
        z = pr[2] + dz
        u = f * pr[0] / z + w / 2.0
        v = f * pr[1] / z + h / 2.0
        dst_2d.append([u, v])
    dst_2d = np.array(dst_2d, dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_2d, dst_2d)
    warped = cv2.warpPerspective(
        img, H, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(232, 232, 232),
    )
    gt_warped = cv2.perspectiveTransform(gt_poly.reshape(1, 4, 2), H).reshape(4, 2)
    return warped, gt_warped


def apply_contrast_noise(img: np.ndarray, alpha: float, noise_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Снижение контраста (выцветание чека/слабый свет) + гауссов шум сенсора."""
    if alpha >= 0.999:
        return img.copy()
    arr = img.astype(np.float32)
    arr = 128.0 + alpha * (arr - 128.0)
    arr += rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)
    return np.clip(arr, 0, 255).astype(np.uint8)


# =============================================================================
# 6. ПРОВЕДЕНИЕ ЭКСПЕРИМЕНТОВ
# =============================================================================

def run_1d_experiments(detectors: QRBenchmarkDetectors, samples: List[Dict]) -> pd.DataFrame:
    """1D стресс-тесты: Motion Blur, Perspective Tilt, Low Contrast + Noise."""
    rng = np.random.default_rng(SEED + 100)
    rows = []

    experiments = [
        ("motion_blur", BLUR_KERNELS),
        ("perspective_deg", PERSPECTIVE_ANGLES),
        ("contrast_alpha", CONTRAST_ALPHAS),
    ]

    for factor_name, levels in experiments:
        print(f"  -> Прогон 1D-фактора: {factor_name} ({len(levels)} уровней x {len(samples)} кодов)...")
        for lvl in levels:
            for s in samples:
                img = s["image"]
                gt_poly = s["gt_poly"]

                if factor_name == "motion_blur":
                    distorted = apply_motion_blur(img, int(lvl), s["blur_angle"])
                    poly = gt_poly
                elif factor_name == "perspective_deg":
                    distorted, poly = apply_perspective_3d(img, gt_poly, float(lvl), s["tilt_sign"])
                else:
                    distorted = apply_contrast_noise(img, float(lvl), NOISE_SIGMA, rng)
                    poly = gt_poly

                for method_name, fn in [("OpenCV", detectors.eval_opencv), ("WeChatQRCode", detectors.eval_wechat)]:
                    res = fn(distorted, s["payload"], poly)
                    rows.append({
                        "factor": factor_name,
                        "level": float(lvl),
                        "sample_id": s["sample_id"],
                        "qr_version": s["version"],
                        "method": method_name,
                        "detected": int(res.detected),
                        "decoded_exact": int(res.decoded_exact),
                        "outcome": res.outcome,
                        "iou": res.iou,
                        "latency_ms": res.latency_ms,
                    })

    return pd.DataFrame(rows)


def run_2d_stress_grid(detectors: QRBenchmarkDetectors, samples: List[Dict]) -> pd.DataFrame:
    """2D комбинированный эксперимент (Motion Blur x Perspective Tilt)."""
    sub = samples[:N_GRID_CODES]
    rows = []
    print(f"  -> Прогон 2D-сетки Blur x Perspective ({len(GRID_BLUR)}x{len(GRID_ANGLES)} ячеек x {len(sub)} кодов)...")
    for k in GRID_BLUR:
        for ang in GRID_ANGLES:
            for s in sub:
                warped, poly = apply_perspective_3d(s["image"], s["gt_poly"], float(ang), s["tilt_sign"])
                distorted = apply_motion_blur(warped, int(k), s["blur_angle"])
                for method_name, fn in [("OpenCV", detectors.eval_opencv), ("WeChatQRCode", detectors.eval_wechat)]:
                    res = fn(distorted, s["payload"], poly)
                    rows.append({
                        "blur_k": int(k),
                        "angle_deg": int(ang),
                        "sample_id": s["sample_id"],
                        "method": method_name,
                        "detected": int(res.detected),
                        "decoded_exact": int(res.decoded_exact),
                        "outcome": res.outcome,
                        "latency_ms": res.latency_ms,
                    })
    return pd.DataFrame(rows)


def run_realworld_benchmark(
    detectors: QRBenchmarkDetectors,
    real_records: List[Dict],
) -> Tuple[pd.DataFrame, List[Dict]]:
    """Внешняя валидация на реальных фотографиях ZXing Blackbox."""
    if not real_records:
        return pd.DataFrame(), []

    rows = []
    gallery_items = []
    print(f"  -> Прогон реальных фотографий ZXing ({len(real_records)} фото)...")
    for rec in real_records:
        img = imread_unicode(REALWORLD_DIR / rec["rel_path"])
        if img is None:
            continue
        res_cv = detectors.eval_opencv(img, rec["gt_text"], gt_poly=None)
        res_wc = detectors.eval_wechat(img, rec["gt_text"], gt_poly=None)

        for method_name, res in [("OpenCV", res_cv), ("WeChatQRCode", res_wc)]:
            rows.append({
                "image_id": rec["id"],
                "suite": rec["suite"],
                "suite_desc": rec["suite_desc"],
                "width": rec["width"],
                "height": rec["height"],
                "method": method_name,
                "detected": int(res.detected),
                "decoded_exact": int(res.decoded_exact),
                "outcome": res.outcome,
                "latency_ms": res.latency_ms,
            })

        gallery_items.append({
            "rec": rec,
            "img": img,
            "opencv": res_cv,
            "wechat": res_wc,
        })

    return pd.DataFrame(rows), gallery_items


# =============================================================================
# 7. ВИЗУАЛИЗАЦИЯ (ПУБЛИКАЦИОННЫЙ СТИЛЬ, 300 DPI)
# =============================================================================

def setup_matplotlib_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#DDDDDD",
    })


def plot_fig1_main_curves(df1d: pd.DataFrame, out_path: Path) -> None:
    """ГЛАВНЫЙ РИСУНОК: 3 панели 1D-зависимостей с 95% ДИ Уилсона."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
    configs = [
        ("motion_blur", "Смаз движения (Motion Blur)", "Длина ядра смаза k, px", False),
        ("perspective_deg", "Перспективный наклон (3D-проекция)", "Угол наклона плоскости θ, °", False),
        ("contrast_alpha", "Снижение контраста + шум (σ=12)", "Коэффициент контраста α (слева → хуже)", True),
    ]

    for ax, (factor, title, xlabel, invert_x) in zip(axes, configs):
        sub = df1d[df1d["factor"] == factor]
        for method, color, marker, ls in [
            ("OpenCV", COLOR_OPENCV, "o", "--"),
            ("WeChatQRCode", COLOR_WECHAT, "s", "-"),
        ]:
            ms = sub[sub["method"] == method]
            levels = sorted(ms["level"].unique())
            rates, lows, highs = [], [], []
            for lv in levels:
                g = ms[ms["level"] == lv]
                r, lo, hi = wilson_ci(int(g["decoded_exact"].sum()), len(g))
                rates.append(r * 100.0)
                lows.append(lo * 100.0)
                highs.append(hi * 100.0)

            ax.plot(levels, rates, color=color, marker=marker, linestyle=ls,
                    linewidth=2.3, markersize=6, label=method)
            ax.fill_between(levels, lows, highs, color=color, alpha=0.16)

        ax.set_title(title, pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-4, 106)
        ax.axhline(50, color="#888888", linestyle=":", linewidth=1.0, alpha=0.7)
        if invert_x:
            ax.invert_xaxis()

    axes[0].set_ylabel("Доля точного декодирования (Decode Success Rate), %")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=11)
    fig.suptitle(
        f"Устойчивость декодирования QR-кодов к искажениям (N = {N_SYNTH_CODES} кодов/уровень, полосы — 95% ДИ Уилсона)",
        fontsize=13, fontweight="bold", y=1.09,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_failure_and_latency(df1d: pd.DataFrame, out_path: Path) -> None:
    """Декомпозиция отказов (Decoded / Detected Only / Missed) + сравнение времени обработки (Latency)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    factors = [
        ("motion_blur", "Motion Blur"),
        ("perspective_deg", "Перспектива"),
        ("contrast_alpha", "Контраст+Шум"),
    ]
    x_labels = []
    dec_vals, det_only_vals, miss_vals = [], [], []

    for fkey, flabel in factors:
        for method, short in [("OpenCV", "CV"), ("WeChatQRCode", "WC")]:
            g = df1d[(df1d["factor"] == fkey) & (df1d["method"] == method)]
            n = max(1, len(g))
            dec_vals.append((g["outcome"] == "Decoded").sum() / n * 100.0)
            det_only_vals.append((g["outcome"] == "Detected_Only").sum() / n * 100.0)
            miss_vals.append(((g["outcome"] == "Missed") | (g["outcome"] == "Wrong_Decode")).sum() / n * 100.0)
            x_labels.append(f"{flabel}\n({short})")

    x = np.arange(len(x_labels))
    w = 0.62
    ax1.bar(x, dec_vals, w, label="Декодировано точно", color=COLOR_OK)
    ax1.bar(x, det_only_vals, w, bottom=dec_vals, label="Найдено, но не декодировано", color=COLOR_WARN)
    bottom2 = np.array(dec_vals) + np.array(det_only_vals)
    ax1.bar(x, miss_vals, w, bottom=bottom2, label="Не найдено (провал детектора)", color=COLOR_FAIL, alpha=0.88)

    for i in range(len(x)):
        if dec_vals[i] >= 8:
            ax1.text(x[i], dec_vals[i] / 2, f"{dec_vals[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if det_only_vals[i] >= 8:
            ax1.text(x[i], dec_vals[i] + det_only_vals[i] / 2, f"{det_only_vals[i]:.0f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=9)
        if miss_vals[i] >= 8:
            ax1.text(x[i], bottom2[i] + miss_vals[i] / 2, f"{miss_vals[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9.5)
    ax1.set_ylabel("Доля изображений, %")
    ax1.set_ylim(0, 108)
    ax1.set_title("Декомпозиция отказов: Детекция vs Декодирование\n(CV = OpenCV, WC = WeChatQRCode)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9)

    lat_cv = df1d[df1d["method"] == "OpenCV"]["latency_ms"].values
    lat_wc = df1d[df1d["method"] == "WeChatQRCode"]["latency_ms"].values
    bp = ax2.boxplot(
        [lat_cv, lat_wc],
        tick_labels=["OpenCV\nQRCodeDetector", "WeChatQRCode\n(CNN + ZXing)"],
        patch_artist=True,
        showfliers=False,
        widths=0.45,
        medianprops={"color": "#111111", "linewidth": 2.0},
    )
    bp["boxes"][0].set_facecolor(COLOR_OPENCV)
    bp["boxes"][0].set_alpha(0.65)
    bp["boxes"][1].set_facecolor(COLOR_WECHAT)
    bp["boxes"][1].set_alpha(0.65)

    for idx, arr in enumerate([lat_cv, lat_wc], start=1):
        med = float(np.median(arr))
        q25, q75 = np.percentile(arr, [25, 75])
        ax2.text(
            idx, q75 + (max(np.percentile(lat_wc, 75), np.percentile(lat_cv, 75)) * 0.08 + 0.8),
            f"Мед: {med:.1f} мс\nIQR: [{q25:.1f}; {q75:.1f}]",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
        )

    ax2.set_ylabel("Время обработки кадра (CPU), мс")
    ax2.set_title("Вычислительная стоимость (без выбросов)")
    ax2.set_ylim(0, max(np.percentile(lat_wc, 95), np.percentile(lat_cv, 95)) * 1.35 + 2.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_2d_heatmap(df2d: pd.DataFrame, out_path: Path) -> None:
    """2D-тепловая карта комбинированных искажений: OpenCV, WeChat и карта преимущества Δ."""
    def make_matrix(method: str) -> np.ndarray:
        sub = df2d[df2d["method"] == method]
        mat = np.zeros((len(GRID_BLUR), len(GRID_ANGLES)), dtype=np.float64)
        for i, k in enumerate(GRID_BLUR):
            for j, ang in enumerate(GRID_ANGLES):
                g = sub[(sub["blur_k"] == k) & (sub["angle_deg"] == ang)]
                mat[i, j] = g["decoded_exact"].mean() * 100.0 if len(g) else 0.0
        return mat

    mat_cv = make_matrix("OpenCV")
    mat_wc = make_matrix("WeChatQRCode")
    mat_diff = mat_wc - mat_cv

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    panels = [
        (mat_cv, "OpenCV QRCodeDetector (%)", "YlGnBu", 0, 100, "{:.0f}%"),
        (mat_wc, "WeChatQRCode (%)", "YlGnBu", 0, 100, "{:.0f}%"),
        (mat_diff, "Преимущество Δ = WeChat − OpenCV (п.п.)", "RdYlGn", -50, 100, "{:+.0f}"),
    ]

    for ax, (mat, title, cmap, vmin, vmax, fmt) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(GRID_ANGLES)))
        ax.set_xticklabels([f"{a}°" for a in GRID_ANGLES])
        ax.set_yticks(range(len(GRID_BLUR)))
        ax.set_yticklabels([f"k={k}" for k in GRID_BLUR])
        ax.set_xlabel("Перспективный наклон θ")
        ax.set_title(title, pad=10)
        ax.grid(False)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if (cmap == "YlGnBu" and val > 55) or (cmap == "RdYlGn" and val > 65) else "#111111"
                ax.text(j, i, fmt.format(val), ha="center", va="center", color=txt_color, fontweight="bold", fontsize=10)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    axes[0].set_ylabel("Смаз движения (длина ядра k, px)")
    fig.suptitle(
        f"Комбинированное искажение (Blur × Perspective, N = {N_GRID_CODES} кодов/ячейку): зоны применимости методов",
        fontsize=13, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_realworld_gallery(df_real: pd.DataFrame, gallery_items: List[Dict], out_path: Path) -> None:
    """Визуальная галерея реальных фотографий ZXing + наложенные детекции обоих методов."""
    if not gallery_items:
        return

    scored = []
    for item in gallery_items:
        cv_ok = item["opencv"].decoded_exact
        wc_ok = item["wechat"].decoded_exact
        priority = 3 if (wc_ok and not cv_ok) else (2 if (not wc_ok and not cv_ok) else (2 if (cv_ok and not wc_ok) else 1))
        scored.append((priority, item))
    scored.sort(key=lambda x: (-x[0], x[1]["rec"]["id"]))
    chosen = [x[1] for x in scored[:8]]

    ncols = 4
    nrows = math.ceil(len(chosen) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.1 * nrows))
    axes = np.atleast_2d(axes)

    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx >= len(chosen):
            ax.axis("off")
            continue

        item = chosen[idx]
        vis = item["img"].copy()
        h, w = vis.shape[:2]
        thick = max(2, int(min(h, w) / 140))

        if item["opencv"].polygon is not None:
            pts = item["opencv"].polygon.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (180, 90, 20), thick + 1)
        if item["wechat"].polygon is not None:
            pts = item["wechat"].polygon.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (2, 110, 230), thick)

        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        ax.imshow(vis_rgb)
        ax.set_xticks([])
        ax.set_yticks([])

        cv_tag = "OK" if item["opencv"].decoded_exact else ("DET" if item["opencv"].detected else "FAIL")
        wc_tag = "OK" if item["wechat"].decoded_exact else ("DET" if item["wechat"].detected else "FAIL")
        ax.set_title(
            f"{item['rec']['id']} ({w}×{h})\nOpenCV: {cv_tag}  |  WeChat: {wc_tag}",
            fontsize=9.5,
            color="#111111",
        )

    p_cv = mpatches.Patch(color=COLOR_OPENCV, label="Контур OpenCV QRCodeDetector")
    p_wc = mpatches.Patch(color=COLOR_WECHAT, label="Контур WeChatQRCode (CNN)")
    fig.legend(handles=[p_cv, p_wc], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), fontsize=10.5)

    cv_rate = df_real[df_real["method"] == "OpenCV"]["decoded_exact"].mean() * 100.0
    wc_rate = df_real[df_real["method"] == "WeChatQRCode"]["decoded_exact"].mean() * 100.0
    fig.suptitle(
        f"Внешняя валидация на реальных фото ZXing Blackbox (N={len(gallery_items)}): "
        f"OpenCV = {cv_rate:.1f}% vs WeChatQRCode = {wc_rate:.1f}%",
        fontsize=12.5, fontweight="bold", y=1.06,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 8. ГЕНЕРАЦИЯ ОТЧЁТА ДЛЯ «БЛОКНОТОВ» / АННОТАЦИИ
# =============================================================================

def generate_markdown_report(
    df1d: pd.DataFrame,
    df2d: pd.DataFrame,
    df_real: pd.DataFrame,
    samples: List[Dict],
    real_records: List[Dict],
    model_fmt: str,
    out_path: Path,
) -> None:
    """Формирует полный структурированный отчёт со всеми цифрами для NotebookLM и аннотации."""
    lines: List[str] = []
    lines.append("# Итоговый отчёт по вычислительному эксперименту (ОЦИ, осень 2026)")
    lines.append("")
    lines.append("## 1. Тема, исследовательский вопрос и гипотеза")
    lines.append("- **Тема:** Детекция и декодирование искажённых QR-кодов: сравнение классического алгоритма OpenCV (`QRCodeDetector`) и нейросетевого пайплайна `WeChatQRCode`.")
    lines.append("- **Исследовательский вопрос:** Как интенсивность смаза движения (Motion Blur), угол перспективного наклона и снижение контраста на фоне шума влияют на долю успешного декодирования, геометрическую точность локализации (IoU) и время обработки классического алгоритма `OpenCV QRCodeDetector` и нейросетевого метода `WeChatQRCode`?")
    lines.append("- **Гипотеза:** В номинальных условиях оба метода достигают ~100% точности, причём классический OpenCV заметно быстрее; однако при росте смаза, перспективного наклона и падении контраста `OpenCV QRCodeDetector` резко деградирует на этапе локализации шаблонов `1:1:3:1:1`, тогда как `WeChatQRCode` (SSD CNN + Super-Resolution + ZXing) сохраняет работоспособность в существенно более широком диапазоне искажений ценой умеренного роста задержки.")
    lines.append("")

    versions = sorted(set(s["version"] for s in samples))
    real_widths = [r["width"] for r in real_records]
    real_heights = [r["height"] for r in real_records]
    lines.append("## 2. Описание данных (по 10 пунктам требований)")
    lines.append("Эксперимент опирается на **два взаимодополняющих набора данных**:")
    lines.append("1. **Источник:** (А) программно сгенерированный синтетический набор (`python-qrcode`, ECC=M) с реалистичными строками (СБП, чеки ОФД, логистика, URL); (Б) внешняя валидационная выборка реальных фотографий из открытого эталонного бенчмарка **ZXing Blackbox** (`github.com/zxing/zxing`, наборы `qrcode-2`, `qrcode-3`, `qrcode-4`, `qrcode-6`, Apache-2.0).")
    lines.append(f"2. **Количество изображений:** синтетика — {len(samples)} базовых уникальных QR-кодов → **{len(df1d) // 2}** тестовых кадров в 1D-экспериментах + **{len(df2d) // 2}** кадров в 2D-сетке; реальные фото ZXing — **{len(real_records)}** фотографий.")
    lines.append(f"3. **Размер изображений:** синтетика — фиксированный `{CANVAS_SIZE}×{CANVAS_SIZE}` px (размер QR-кода `{QR_DISPLAY_SIZE}×{QR_DISPLAY_SIZE}` px); реальные фото ZXing — от `{min(real_widths) if real_widths else 0}×{min(real_heights) if real_heights else 0}` до `{max(real_widths) if real_widths else 0}×{max(real_heights) if real_heights else 0}` px.")
    lines.append("4. **Число каналов:** 3 канала (BGR/RGB).")
    lines.append("5. **Тип данных:** `uint8` (интенсивность пикселей `[0..255]`).")
    lines.append("6. **Содержательный смысл:** 2D-матричные коды стандарта ISO/IEC 18004 (версии " + ", ".join(map(str, versions)) + ", коррекция Рида — Соломона уровня M = 15% восстановления), имитирующие сканирование в СБП, на чеках и в логистике.")
    lines.append("7. **Разметка и способ получения:** для синтетики эталонный текст и точные координаты 4 углов QR-матрицы вычисляются аналитически (с применением той же матрицы гомографии `H`); для ZXing эталонный текст загружается из официальных парных файлов `.txt`.")
    lines.append("8. **Структура выборки:** 3 независимых 1D-стресса (11 уровней смаза, 10 углов перспективы, 9 уровней контраста), 2D-решётка `5×5` (Blur × Perspective) и 4 страты сложности реальных фотографий.")
    lines.append("9. **Критерии включения/исключения:** для реальных фото включались только изображения с наличием официальной текстовой разметки `.txt`, размером файла ≤ 6 МБ и корректным декодированием файла; многокодовые сцены в синтетике исключены для чистоты изоляции факторов.")
    lines.append("10. **Известные ограничения данных:** синтетические искажения применяются по отдельности (или парами в 2D-сетке) и не воспроизводят в полной мере сложные оптические блики от ламинирования и нелинейное смятие бумаги; реальная подвыборка ZXing ограничена 16 фотографиями.")
    lines.append("")

    weights_desc = (
        "ONNX-веса `detect.onnx` и `sr.onnx` из официального набора моделей OpenCV (`opencv/opencv_extra`, ветка `5.x`, `testdata/dnn/wechat_2021-01`, авторы — WeChatCV, лицензия Apache-2.0)"
        if model_fmt == "onnx"
        else "Caffe-веса `detect.prototxt`, `detect.caffemodel`, `sr.prototxt`, `sr.caffemodel` из репозитория `WeChatCV/opencv_3rdparty` (ветка `wechat_qrcode`, лицензия Apache-2.0)"
    )
    lines.append("## 3. Сравниваемые методы и источники реализаций")
    lines.append(f"- **Среда выполнения:** Python {platform.python_version()}, OpenCV {cv2.__version__}, CPU ({platform.processor() or platform.machine()}).")
    lines.append("- **Базовый метод:** `cv2.QRCodeDetector` (OpenCV) — пороговая бинаризация, поиск 3 поисковых шаблонов (finder patterns) по соотношению полос `1:1:3:1:1`, выравнивание гомографией, сэмплирование модулей и декодирование Рида — Соломона.")
    lines.append(f"- **Метод сравнения:** `cv2.wechat_qrcode_WeChatQRCode` (OpenCV Contrib) — каскад из лёгкого SSD CNN-детектора, CNN Super-Resolution для мелких/размытых кодов и классического декодера ZXing. Источник весов: {weights_desc}.")
    lines.append("")

    lines.append("## 4. Основные численные результаты (1D стресс-тесты)")
    for factor, label in [
        ("motion_blur", "Смаз движения (Motion Blur, k px)"),
        ("perspective_deg", "Перспективный наклон (θ°)"),
        ("contrast_alpha", "Контраст α + шум (σ=12)"),
    ]:
        lines.append(f"\n### {label}")
        lines.append("| Уровень | OpenCV Decode % [95% ДИ] | WeChat Decode % [95% ДИ] | OpenCV Det % | WeChat Det % | Δ (WeChat−CV), п.п. |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        sub = df1d[df1d["factor"] == factor]
        for lv in sorted(sub["level"].unique(), reverse=(factor == "contrast_alpha")):
            g_cv = sub[(sub["level"] == lv) & (sub["method"] == "OpenCV")]
            g_wc = sub[(sub["level"] == lv) & (sub["method"] == "WeChatQRCode")]
            r_cv, lo_cv, hi_cv = wilson_ci(int(g_cv["decoded_exact"].sum()), len(g_cv))
            r_wc, lo_wc, hi_wc = wilson_ci(int(g_wc["decoded_exact"].sum()), len(g_wc))
            d_cv = g_cv["detected"].mean() * 100.0
            d_wc = g_wc["detected"].mean() * 100.0
            delta = (r_wc - r_cv) * 100.0
            lines.append(
                f"| {lv:g} | {r_cv*100:.1f}% [{lo_cv*100:.1f}; {hi_cv*100:.1f}] "
                f"| {r_wc*100:.1f}% [{lo_wc*100:.1f}; {hi_wc*100:.1f}] "
                f"| {d_cv:.1f}% | {d_wc:.1f}% | {delta:+.1f} |"
            )

    lines.append("\n## 5. Скорость обработки (Latency) и геометрическая точность (IoU)")
    lines.append("| Метод | Общий Decode Rate (1D) | Средний IoU (где найден) | Latency Медиана (мс) | Latency IQR [Q25; Q75] (мс) |")
    lines.append("|---|---:|---:|---:|---:|")
    for method in ["OpenCV", "WeChatQRCode"]:
        g = df1d[df1d["method"] == method]
        dec = g["decoded_exact"].mean() * 100.0
        iou_det = g[g["detected"] == 1]["iou"].mean()
        med = float(np.median(g["latency_ms"]))
        q25, q75 = np.percentile(g["latency_ms"], [25, 75])
        lines.append(f"| {method} | {dec:.1f}% | {iou_det:.3f} | {med:.2f} | [{q25:.2f}; {q75:.2f}] |")

    lines.append("\n## 6. Декомпозиция отказов (Анализ ошибок)")
    lines.append("| Метод | Декодировано точно | Найдено, но не декодировано | Не найдено (провал локализации) | Ошибочное декодирование |")
    lines.append("|---|---:|---:|---:|---:|")
    for method in ["OpenCV", "WeChatQRCode"]:
        g = df1d[df1d["method"] == method]
        n = max(1, len(g))
        p_dec = (g["outcome"] == "Decoded").sum() / n * 100
        p_det = (g["outcome"] == "Detected_Only").sum() / n * 100
        p_mis = (g["outcome"] == "Missed").sum() / n * 100
        p_wrg = (g["outcome"] == "Wrong_Decode").sum() / n * 100
        lines.append(f"| {method} | {p_dec:.1f}% | {p_det:.1f}% | {p_mis:.1f}% | {p_wrg:.1f}% |")

    if len(df_real) > 0:
        lines.append("\n## 7. Внешняя валидация на реальных фотографиях (ZXing Blackbox)")
        lines.append("| Набор сложности | Фото | OpenCV Decode % | WeChat Decode % | OpenCV Мед. мс | WeChat Мед. мс |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for suite, desc, _ in ZXING_SUITES:
            gs = df_real[df_real["suite"] == suite]
            if len(gs) == 0:
                continue
            g_cv = gs[gs["method"] == "OpenCV"]
            g_wc = gs[gs["method"] == "WeChatQRCode"]
            lines.append(
                f"| `{suite}` ({desc}) | {len(g_cv)} | {g_cv['decoded_exact'].mean()*100:.1f}% "
                f"| {g_wc['decoded_exact'].mean()*100:.1f}% "
                f"| {np.median(g_cv['latency_ms']):.1f} | {np.median(g_wc['latency_ms']):.1f} |"
            )
        tot_cv = df_real[df_real["method"] == "OpenCV"]
        tot_wc = df_real[df_real["method"] == "WeChatQRCode"]
        r_cv, lo_cv, hi_cv = wilson_ci(int(tot_cv["decoded_exact"].sum()), len(tot_cv))
        r_wc, lo_wc, hi_wc = wilson_ci(int(tot_wc["decoded_exact"].sum()), len(tot_wc))
        lines.append(
            f"| **ИТОГО (ZXing)** | **{len(tot_cv)}** "
            f"| **{r_cv*100:.1f}% [{lo_cv*100:.1f}; {hi_cv*100:.1f}]** "
            f"| **{r_wc*100:.1f}% [{lo_wc*100:.1f}; {hi_wc*100:.1f}]** "
            f"| **{np.median(tot_cv['latency_ms']):.1f}** | **{np.median(tot_wc['latency_ms']):.1f}** |"
        )

    lines.append("\n## 8. Сгенерированные графики")
    lines.append("- `outputs/figures/fig1_main_curves.png` — **Главный рисунок**: 1D-кривые устойчивости с 95% ДИ Уилсона.")
    lines.append("- `outputs/figures/fig2_failure_decomposition.png` — Декомпозиция отказов + боксплоты времени обработки.")
    lines.append("- `outputs/figures/fig3_2d_advantage_map.png` — 2D-карта комбинированных искажений и зоны преимущества WeChatQRCode.")
    if len(df_real) > 0:
        lines.append("- `outputs/figures/fig4_realworld_gallery.png` — Визуальный разбор реальных фотографий ZXing с наложенными детекциями.")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 9. ГЛАВНАЯ ТОЧКА ВХОДА
# =============================================================================

def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print_banner("ЭКСПЕРИМЕНТ ОЦИ: OpenCV QRCodeDetector vs WeChatQRCode")
    print(f"  Python: {platform.python_version()} | OpenCV: {cv2.__version__} | ОС: {platform.system()}")

    print_banner("ШАГ 1/5. Подготовка весов WeChatQRCode и инициализация моделей")
    model_dir, model_fmt = ensure_wechat_models()
    detectors = QRBenchmarkDetectors(model_dir, model_fmt)
    print(f"  [OK] Модели готовы (Stage-1 SSD probe: {'активен' if detectors.wechat_ssd_net is not None else 'выкл'}).")

    print_banner("ШАГ 2/5. Загрузка реальной выборки ZXing Blackbox и генерация синтетики")
    real_records = fetch_zxing_realworld_dataset()
    samples = generate_synthetic_base_dataset(N_SYNTH_CODES, seed=SEED)
    print(f"  [OK] Синтетика: {len(samples)} уникальных QR-кодов ({CANVAS_SIZE}x{CANVAS_SIZE}, ECC=M).")
    print(f"  [OK] Реальные фото ZXing: {len(real_records)} изображений с эталонной разметкой .txt.")

    print_banner("ШАГ 3/5. Вычислительные эксперименты (1D + 2D + Real-World)")
    df1d = run_1d_experiments(detectors, samples)
    df2d = run_2d_stress_grid(detectors, samples)
    df_real, gallery_items = run_realworld_benchmark(detectors, real_records)

    df1d.to_csv(OUT_DIR / "results_1d_synthetic.csv", index=False, encoding="utf-8-sig")
    df2d.to_csv(OUT_DIR / "results_2d_grid.csv", index=False, encoding="utf-8-sig")
    if len(df_real) > 0:
        df_real.to_csv(OUT_DIR / "results_realworld.csv", index=False, encoding="utf-8-sig")

    print_banner("ШАГ 4/5. Построение графиков (300 DPI) и отчёта для NotebookLM")
    setup_matplotlib_style()
    plot_fig1_main_curves(df1d, FIG_DIR / "fig1_main_curves.png")
    plot_fig2_failure_and_latency(df1d, FIG_DIR / "fig2_failure_decomposition.png")
    plot_fig3_2d_heatmap(df2d, FIG_DIR / "fig3_2d_advantage_map.png")
    plot_fig4_realworld_gallery(df_real, gallery_items, FIG_DIR / "fig4_realworld_gallery.png")
    generate_markdown_report(df1d, df2d, df_real, samples, real_records, model_fmt, OUT_DIR / "report_for_notebooklm.md")

    print_banner("ШАГ 5/5. ИТОГОВАЯ СВОДКА РЕЗУЛЬТАТОВ")
    summary_rows = []
    for method in ["OpenCV", "WeChatQRCode"]:
        g1 = df1d[df1d["method"] == method]
        g2 = df2d[df2d["method"] == method]
        gr = df_real[df_real["method"] == method] if len(df_real) else pd.DataFrame()
        med_ms = float(np.median(g1["latency_ms"]))
        q25, q75 = np.percentile(g1["latency_ms"], [25, 75])
        real_str = f"{gr['decoded_exact'].mean()*100:.1f}% ({int(gr['decoded_exact'].sum())}/{len(gr)})" if len(gr) else "N/A"
        summary_rows.append([
            method,
            f"{g1['decoded_exact'].mean()*100:.1f}%",
            f"{g2['decoded_exact'].mean()*100:.1f}%",
            real_str,
            f"{g1[g1['detected']==1]['iou'].mean():.3f}",
            f"{med_ms:.1f} [{q25:.1f}..{q75:.1f}]",
        ])

    print_table(
        ["Метод", "1D Ср. Decode", "2D Сетка", "Реальные ZXing", "Ср. IoU", "Latency (мс, мед [IQR])"],
        summary_rows,
    )

    elapsed = time.perf_counter() - t_start
    print(f"\n  Готово за {elapsed:.1f} сек!")
    print(f"  Графики: {FIG_DIR}")
    print(f"  Отчёт для Блокнотов и аннотации: {OUT_DIR / 'report_for_notebooklm.md'}\n")


if __name__ == "__main__":
    main()
