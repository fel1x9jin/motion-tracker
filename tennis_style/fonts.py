"""找一个能写中文的字体。找不到就返回 None，调用方改用英文。"""
from __future__ import annotations

import os
from typing import Optional

FONT_CANDIDATES = [
    os.environ.get("TENNIS_FONT", ""),
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
]


def font_path() -> Optional[str]:
    for path in FONT_CANDIDATES:
        if path and os.path.isfile(path):
            return path
    return None


def truetype(size: int):
    path = font_path()
    if not path:
        return None
    try:
        from PIL import ImageFont
        return ImageFont.truetype(path, max(8, int(size)))
    except (OSError, ImportError):
        return None
