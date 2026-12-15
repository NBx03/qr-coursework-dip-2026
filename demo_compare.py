#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Быстрая демонстрация сравнения OpenCV QRCodeDetector и WeChatQRCode
на произвольном изображении с визуализацией контуров детекции.

Пример запуска:
    python demo_compare.py data/realworld_zxing/qrcode-3/14.png
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from qr_benchmark import ensure_wechat_models, imread_unicode, imwrite_unicode


def run_demo(image_path: Path, out_path: Path) -> None:
    img = imread_unicode(image_path)
    if img is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {image_path}")

    model_dir, model_fmt = ensure_wechat_models()
    cv_det = cv2.QRCodeDetector()
    if model_fmt == "onnx":
        wc_det = cv2.wechat_qrcode_WeChatQRCode(
            str(model_dir / "detect.onnx"),
            str(model_dir / "sr.onnx"),
        )
    else:
        wc_det = cv2.wechat_qrcode_WeChatQRCode(
            str(model_dir / "detect.prototxt"),
            str(model_dir / "detect.caffemodel"),
            str(model_dir / "sr.prototxt"),
            str(model_dir / "sr.caffemodel"),
        )

    # Короткий warm-up
    dummy = np.full((128, 128, 3), 255, dtype=np.uint8)
    cv_det.detectAndDecode(dummy)
    wc_det.detectAndDecode(dummy)

    # 1. OpenCV QRCodeDetector
    t0 = time.perf_counter()
    cv_text, cv_pts, _ = cv_det.detectAndDecode(img)
    cv_ms = (time.perf_counter() - t0) * 1000.0
    cv_text = (cv_text or "").strip()

    # 2. WeChatQRCode
    t0 = time.perf_counter()
    wc_texts, wc_pts_list = wc_det.detectAndDecode(img)
    wc_ms = (time.perf_counter() - t0) * 1000.0
    wc_text = wc_texts[0].strip() if wc_texts else ""

    print(f"\nФайл: {image_path} ({img.shape[1]}x{img.shape[0]} px)")
    print("-" * 64)
    print(f"[OpenCV]       Время: {cv_ms:6.2f} мс | Статус: {'OK' if cv_text else 'FAIL'}")
    if cv_text:
        print(f"               Текст:  {cv_text}")
    print(f"[WeChatQRCode] Время: {wc_ms:6.2f} мс | Статус: {'OK' if wc_text else 'FAIL'}")
    if wc_text:
        print(f"               Текст:  {wc_text}")
    print("-" * 64)

    # Визуализация наложенных контуров
    vis = img.copy()
    thick = max(2, int(min(img.shape[:2]) / 130))
    if cv_pts is not None and cv_pts.size >= 8:
        pts = cv_pts.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(vis, [pts], True, (158, 94, 27), thick + 1)
    if wc_pts_list:
        pts = np.asarray(wc_pts_list[0], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (2, 95, 217), thick)

    imwrite_unicode(out_path, vis)
    print(f"Результат с контурами сохранён в: {out_path}\n")


if __name__ == "__main__":
    default_img = Path("data/realworld_zxing/qrcode-3/14.png")
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else default_img
    out = Path("outputs/demo_result.png")
    run_demo(target, out)