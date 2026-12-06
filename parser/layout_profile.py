"""Standalone 1024x768 offline layout profile & scene dictionary for `learning_center.parser`.

Decoupled from `biz_center` runtime state while matching the exact 1024x768 game client coordinate space.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Dict, Optional, Tuple

ROI = Tuple[int, int, int, int]  # (x, y, w, h)

GAME_RESOLUTION: Tuple[int, int] = (1024, 768)

# Fixed 1024x768 regions empirically calibrated against real recorded sessions.
ROIS: Dict[str, ROI] = {
    "coord_bar": (8, 20, 148, 24),
    "hud_topleft": (0, 0, 155, 72),
    "pet_hp_bar": (850, 5, 50, 8),
    "pet_mp_bar": (850, 17, 50, 8),
    "char_hp_bar": (970, 5, 50, 8),
    "char_mp_bar": (970, 17, 50, 8),
    "quest_tracker_header": (854, 104, 168, 28),
    "quest_tracker_body": (856, 130, 166, 260),
    "dialog_speaker": (222, 336, 150, 28),
    "dialog_panel": (174, 362, 690, 220),
    "dialog_body": (182, 370, 672, 206),
    "char_panel": (708, 148, 312, 412),
    "char_panel_title": (804, 148, 128, 26),
    "char_panel_level": (890, 176, 118, 28),
    "bag_panel": (242, 214, 540, 336),
    "bag_panel_title": (448, 214, 130, 26),
    "friend_panel_header": (780, 140, 240, 36),
    "minimap_title_bar": (220, 172, 580, 44),
    "minimap_body": (200, 216, 610, 370),
    "battle_edge_strip": (1010, 118, 14, 265),
    "battle_menu": (890, 235, 68, 300),
    "auto_battle_float": (12, 560, 186, 124),
    "auto_battle_title": (18, 566, 168, 22),
    "bottom_bar": (0, 728, 1024, 40),
    "hotbar_skills": (642, 696, 326, 36),
    "playfield": (16, 72, 840, 650),
}

BAG_GRID: Dict[str, int] = {
    "origin_x": 496,
    "origin_y": 274,
    "cell_w": 52,
    "cell_h": 51,
    "rows": 4,
    "cols": 5,
}

# Known MHXY scene names (especially newbie upgrade route + major cities/sects/dungeons)
# used for gentle OCR typo correction without importing biz_center.
KNOWN_SCENES: Tuple[str, ...] = (
    "建邺城",
    "长安城",
    "傲来国",
    "长寿村",
    "朱紫国",
    "西梁女国",
    "宝象国",
    "桃源村",
    "石头城",
    "石头衙门",
    "绿水湾",
    "东海湾",
    "东海海底",
    "东海岩洞",
    "沉船一层",
    "沉船二层",
    "沉船三层",
    "沉船内室",
    "江南野外",
    "大唐国境",
    "大唐境外",
    "大唐官府",
    "化生寺",
    "方寸山",
    "灵台宫",
    "女儿村",
    "神木林",
    "天机城",
    "天宫",
    "凌霄宝殿",
    "龙宫",
    "水晶宫",
    "五庄观",
    "普陀山",
    "潮音洞",
    "花果山",
    "凌波城",
    "魔王寨",
    "狮驼岭",
    "盘丝岭",
    "阴曹地府",
    "无底洞",
    "女魃墓",
    "国子监",
    "国子监书库",
    "云来酒店",
    "长寿郊外",
    "北俱芦洲",
    "花果山",
    "麒麟山",
    "墨家村",
    "建邺衙门",
    "建邺布店",
    "建邺药店",
    "长安书店",
    "长安药店",
    "长安酒店",
    "福隆当铺",
    "大雁塔一层",
    "大雁塔二层",
    "大雁塔三层",
    "大雁塔四层",
    "大雁塔五层",
    "大雁塔六层",
    "金山寺",
    "地狱迷宫一层",
    "海底迷宫一层",
    "龙窟一层",
    "凤巢一层",
    "小西天",
    "丝绸之路",
    "碗子山",
    "波月洞",
    "柳林坡",
    "比丘国",
    "女娲神迹",
    "蓬莱仙岛",
    "解阳山",
    "子母河底",
    "无名鬼城",
    "须弥东界",
)

# High-frequency single-char OCR confusions observed on real MHXY keyframes.
SCENE_ALIASES: Dict[str, str] = {
    "录台宫": "灵台宫",
    "灵台官": "灵台宫",
    "建邢城": "建邺城",
    "建北城": "建邺城",
    "建业城": "建邺城",
    "建邮城": "建邺城",
    "东海海低": "东海海底",
    "沉船内窒": "沉船内室",
    "国子监书率": "国子监书库",
    "石头衙门": "石头衙门",
    "长安成": "长安城",
    "绿水弯": "绿水湾",
    "化生诗": "化生寺",
    "方寸出": "方寸山",
    "云来酒居": "云来酒店",
}

# Known panel hotkeys in MHXY
HOTKEY_PANEL_MAP: Dict[str, str] = {
    "alt+e": "bag",
    "alt+w": "char_panel",
    "alt+q": "quest_panel",
    "alt+f": "friend_panel",
    "alt+p": "pet_panel",
    "alt+o": "pet_panel",
    "alt+s": "system_panel",
    "alt+d": "action_panel",
    "alt+b": "guild_panel",
    "alt+g": "give_panel",
    "alt+a": "attack_mode",
    "tab": "minimap",
}


def rect_contains(rect: ROI, x: int, y: int, pad: int = 0) -> bool:
    rx, ry, rw, rh = rect
    return (rx - pad) <= x < (rx + rw + pad) and (ry - pad) <= y < (ry + rh + pad)


def bag_cell_from_xy(x: int, y: int) -> Optional[Tuple[int, int]]:
    ox = BAG_GRID["origin_x"]
    oy = BAG_GRID["origin_y"]
    cw = BAG_GRID["cell_w"]
    ch = BAG_GRID["cell_h"]
    rows = BAG_GRID["rows"]
    cols = BAG_GRID["cols"]
    if x < ox or y < oy:
        return None
    c = (x - ox) // cw
    r = (y - oy) // ch
    if 0 <= r < rows and 0 <= c < cols:
        return (int(r), int(c))
    return None


def normalize_scene_name(raw: str) -> Tuple[str, float]:
    """Normalize OCR'd scene name against aliases and known scenes dictionary.

    Returns `(canonical_name, match_score)`.
    """
    cleaned = "".join(ch for ch in (raw or "").strip() if "\u4e00" <= ch <= "\u9fff")
    if not cleaned:
        return ("", 0.0)
    if cleaned in KNOWN_SCENES:
        return (cleaned, 1.0)
    if cleaned in SCENE_ALIASES:
        return (SCENE_ALIASES[cleaned], 0.95)

    best_name = cleaned
    best_score = 0.0
    for candidate in KNOWN_SCENES:
        if abs(len(candidate) - len(cleaned)) > 1:
            continue
        score = SequenceMatcher(None, cleaned, candidate).ratio()
        if score > best_score:
            best_score = score
            best_name = candidate

    # Require >= 0.66 similarity (e.g. 2/3 or 3/4 matching Chinese chars) to replace
    if best_score >= 0.66:
        return (best_name, round(best_score, 3))
    return (cleaned, 0.5)
