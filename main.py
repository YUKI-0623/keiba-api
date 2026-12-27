# ====== main.py [Part 1/3] 先頭から貼り付け（10項目総点検・完全修正版） ======
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import lightgbm as lgb
import pandas as pd
import numpy as np
import requests
import re
import time
import pickle
import math
import copy
from datetime import datetime

app = FastAPI(title="競馬シミュレーションAPI (着差修正・中立上り・重複排除・相対斤量・完全版)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = lgb.Booster(model_file='history_model_pro.txt')

with open('encoders_pro.pkl', 'rb') as f:
    encoders = pickle.load(f)

with open('horse_history_db.pkl', 'rb') as f:
    horse_history_db = pickle.load(f)

with open('course_history_db.pkl', 'rb') as f:
    course_history_db = pickle.load(f)

runtime_enriched_db: Dict[str, List[Dict[str, Any]]] = {}
runtime_pedigree_db: Dict[str, Dict[str, str]] = {}
html_response_cache: Dict[str, str] = {}
http_session = requests.Session()

VENUE_META: Dict[str, Dict[str, str]] = {
    "01": {"name": "札幌", "turn": "RIGHT", "slope": "FLAT", "size": "SMALL"},
    "02": {"name": "函館", "turn": "RIGHT", "slope": "FLAT", "size": "SMALL"},
    "03": {"name": "福島", "turn": "RIGHT", "slope": "FLAT", "size": "SMALL"},
    "04": {"name": "新潟", "turn": "LEFT", "slope": "FLAT", "size": "LARGE"},
    "05": {"name": "東京", "turn": "LEFT", "slope": "LONG_SLOPE", "size": "LARGE"},
    "06": {"name": "中山", "turn": "RIGHT", "slope": "STEEP", "size": "SMALL"},
    "07": {"name": "中京", "turn": "LEFT", "slope": "STEEP", "size": "LARGE"},
    "08": {"name": "京都", "turn": "RIGHT", "slope": "DOWN_FLAT", "size": "LARGE"},
    "09": {"name": "阪神", "turn": "RIGHT", "slope": "STEEP", "size": "LARGE"},
    "10": {"name": "小倉", "turn": "RIGHT", "slope": "FLAT", "size": "SMALL"},
}

SIRE_APTITUDE_DB: Dict[str, Dict[str, float]] = {
    "キタサンブラック": {"stamina": 3.0, "heavy": 2.8, "lonspa": 2.2, "dirt_wet": 1.5},
    "エピファネイア": {"stamina": 3.0, "heavy": 2.6, "lonspa": 2.2, "dirt_wet": 1.2},
    "ワールドプレミア": {"stamina": 3.0, "heavy": 2.5, "lonspa": 2.0, "dirt_wet": 1.0},
    "ゴールドシップ": {"stamina": 3.0, "heavy": 3.2, "lonspa": 2.2, "dirt_wet": 1.0},
    "オルフェーヴル": {"stamina": 3.0, "heavy": 3.2, "lonspa": 2.2, "dirt_wet": 2.2},
    "ハーツクライ": {"stamina": 2.8, "heavy": 1.4, "lonspa": 2.0, "dirt_wet": 1.2},
    "ステイゴールド": {"stamina": 3.0, "heavy": 3.0, "lonspa": 2.0, "dirt_wet": 1.2},
    "フィエールマン": {"stamina": 3.0, "heavy": 1.8, "lonspa": 2.0, "dirt_wet": 1.0},
    "サトノダイヤモンド": {"stamina": 2.8, "heavy": 1.8, "lonspa": 1.8, "dirt_wet": 1.0},
    "シュヴァルグラン": {"stamina": 2.8, "heavy": 2.2, "lonspa": 1.8, "dirt_wet": 1.2},
    "マンハッタンカフェ": {"stamina": 2.8, "heavy": 2.2, "lonspa": 1.8, "dirt_wet": 1.5},
    "スクリーンヒーロー": {"stamina": 2.5, "heavy": 2.8, "lonspa": 1.8, "dirt_wet": 1.5},
    "ダンスインザダーク": {"stamina": 3.0, "heavy": 1.6, "lonspa": 2.0, "dirt_wet": 1.0},
    "トニービン": {"stamina": 2.8, "heavy": 2.4, "lonspa": 2.0, "dirt_wet": 1.0},
    "スワーヴリチャード": {"stamina": 2.4, "heavy": 2.6, "lonspa": 2.0, "dirt_wet": 1.8},
    "キズナ": {"stamina": 2.5, "heavy": 3.0, "lonspa": 2.0, "dirt_wet": 2.4},
    "ドゥラメンテ": {"stamina": 2.4, "heavy": 2.5, "lonspa": 1.9, "dirt_wet": 2.2},
    "コントレイル": {"stamina": 2.2, "heavy": 1.2, "lonspa": 1.8, "dirt_wet": 1.4},
    "ディープインパクト": {"stamina": 2.3, "heavy": 0.6, "lonspa": 2.0, "dirt_wet": 0.8},
    "ブラックタイド": {"stamina": 2.4, "heavy": 2.2, "lonspa": 1.8, "dirt_wet": 1.2},
    "レイデオロ": {"stamina": 2.4, "heavy": 2.2, "lonspa": 1.8, "dirt_wet": 1.6},
    "ルーラーシップ": {"stamina": 2.4, "heavy": 2.9, "lonspa": 1.9, "dirt_wet": 2.0},
    "ハービンジャー": {"stamina": 2.3, "heavy": 3.1, "lonspa": 1.9, "dirt_wet": 1.0},
    "キングカメハメハ": {"stamina": 2.0, "heavy": 2.2, "lonspa": 1.5, "dirt_wet": 2.2},
    "サートゥルナーリア": {"stamina": 1.8, "heavy": 1.8, "lonspa": 1.6, "dirt_wet": 1.5},
    "モーリス": {"stamina": 1.9, "heavy": 2.9, "lonspa": 1.8, "dirt_wet": 1.8},
    "ロベルト": {"stamina": 2.2, "heavy": 3.0, "lonspa": 1.8, "dirt_wet": 1.5},
    "サドラーズウェルズ": {"stamina": 3.0, "heavy": 3.2, "lonspa": 2.0, "dirt_wet": 1.0},
    "Galileo": {"stamina": 3.0, "heavy": 3.0, "lonspa": 2.0, "dirt_wet": 1.0},
    "Montjeu": {"stamina": 3.0, "heavy": 3.2, "lonspa": 2.0, "dirt_wet": 1.0},
    "バゴ": {"stamina": 2.4, "heavy": 3.2, "lonspa": 1.8, "dirt_wet": 1.2},
    "ジャスタウェイ": {"stamina": 1.8, "heavy": 1.8, "lonspa": 1.5, "dirt_wet": 1.4},
    "リアルスティール": {"stamina": 1.8, "heavy": 1.4, "lonspa": 1.5, "dirt_wet": 2.0},
    "シルバーステート": {"stamina": 1.7, "heavy": 2.5, "lonspa": 1.5, "dirt_wet": 1.4},
    "アルアイン": {"stamina": 1.8, "heavy": 2.3, "lonspa": 1.5, "dirt_wet": 1.4},
    "リオンディーズ": {"stamina": 2.0, "heavy": 2.2, "lonspa": 1.5, "dirt_wet": 1.8},
    "ブリックスアンドモルタル": {"stamina": 1.6, "heavy": 1.6, "lonspa": 1.4, "dirt_wet": 1.2},
    "エイシンフラッシュ": {"stamina": 2.0, "heavy": 2.0, "lonspa": 1.5, "dirt_wet": 1.2},
    "ノヴェリスト": {"stamina": 2.4, "heavy": 2.7, "lonspa": 1.6, "dirt_wet": 1.2},
    "シンボリクリスエス": {"stamina": 2.2, "heavy": 2.5, "lonspa": 1.8, "dirt_wet": 2.2},
    "ネオユニヴァース": {"stamina": 2.2, "heavy": 2.6, "lonspa": 1.6, "dirt_wet": 2.0},
    "Malibu Moon": {"stamina": 1.8, "heavy": 2.0, "lonspa": 1.5, "dirt_wet": 2.5},
    "ロードカナロア": {"stamina": 0.8, "heavy": 1.4, "lonspa": 1.0, "dirt_wet": 2.4},
    "ダイワメジャー": {"stamina": -0.5, "heavy": 1.9, "lonspa": 0.5, "dirt_wet": 1.8},
    "クロフネ": {"stamina": 0.0, "heavy": 2.2, "lonspa": 0.8, "dirt_wet": 2.8},
    "イスラボニータ": {"stamina": 0.5, "heavy": 1.5, "lonspa": 0.8, "dirt_wet": 1.4},
    "シスキン": {"stamina": 0.5, "heavy": 1.5, "lonspa": 0.8, "dirt_wet": 1.8},
    "ポエティックフレア": {"stamina": 0.5, "heavy": 1.8, "lonspa": 0.8, "dirt_wet": 1.2},
    "ナダル": {"stamina": 1.0, "heavy": 2.4, "lonspa": 1.0, "dirt_wet": 2.8},
    "ドレフォン": {"stamina": 0.5, "heavy": 2.2, "lonspa": 0.8, "dirt_wet": 3.0},
    "マインドユアビスケッツ": {"stamina": 0.5, "heavy": 2.2, "lonspa": 0.8, "dirt_wet": 2.8},
    "グレーターロンドン": {"stamina": -1.2, "heavy": 0.0, "lonspa": 0.5, "dirt_wet": 1.0},
    "ミッキーアイル": {"stamina": -1.5, "heavy": 1.0, "lonspa": 0.2, "dirt_wet": 2.0},
    "ビッグアーサー": {"stamina": -2.0, "heavy": 1.0, "lonspa": 0.0, "dirt_wet": 1.2},
    "ファインニードル": {"stamina": -2.0, "heavy": 1.0, "lonspa": 0.0, "dirt_wet": 1.2},
    "タワーオブロンドン": {"stamina": -1.8, "heavy": 1.0, "lonspa": 0.0, "dirt_wet": 1.2},
    "アドマイヤムーン": {"stamina": -1.5, "heavy": 1.2, "lonspa": 0.0, "dirt_wet": 1.0},
    "サクラバクシンオー": {"stamina": -2.0, "heavy": 1.0, "lonspa": 0.0, "dirt_wet": 1.2},
    "ヘニーヒューズ": {"stamina": -1.5, "heavy": 2.2, "lonspa": 0.2, "dirt_wet": 3.0},
    "シニスターミニスター": {"stamina": -0.5, "heavy": 2.5, "lonspa": 0.5, "dirt_wet": 3.0},
}

KNOWN_HORSE_PEDIGREE: Dict[str, Dict[str, str]] = {
    "ロブチェン": {"sire": "ワールドプレミア", "bms": "Giant's Causeway"},
    "ダノンヒストリー": {"sire": "エピファネイア", "bms": "Malibu Moon"},
    "バステール": {"sire": "キタサンブラック", "bms": "マンハッタンカフェ"},
    "ゴーイントゥスカイ": {"sire": "コントレイル", "bms": "Galileo"},
    "ジャスティンシカゴ": {"sire": "スワーヴリチャード", "bms": "ディープインパクト"},
    "アスクエジンバラ": {"sire": "ドゥラメンテ", "bms": "ハービンジャー"},
    "コンジェスタス": {"sire": "キズナ", "bms": "サドラーズウェルズ"},
    "アウダーシア": {"sire": "キズナ", "bms": "ルーラーシップ"},
    "エムズビギン": {"sire": "キタサンブラック", "bms": "ディープインパクト"},
    "サノノグレーター": {"sire": "グレーターロンドン", "bms": "キングカメハメハ"},
    "シートゥサミット": {"sire": "モーリス", "bms": "サドラーズウェルズ"},
    "マジョレルブルー": {"sire": "レイデオロ", "bms": "Galileo"},
    "ショウナンハヤナミ": {"sire": "エピファネイア", "bms": "ディープインパクト"},
    "ナリタエスペランサ": {"sire": "キタサンブラック", "bms": "キングカメハメハ"},
    "キンググローリー": {"sire": "ハービンジャー", "bms": "ディープインパクト"},
    "ラージアンサンブル": {"sire": "ルーラーシップ", "bms": "ディープインパクト"},
    "チャリングクロス": {"sire": "サートゥルナーリア", "bms": "キングカメハメハ"},
    "ショウナンガルフ": {"sire": "キズナ", "bms": "キングカメハメハ"},
    "レガレイラ": {"sire": "スワーヴリチャード", "bms": "ハービンジャー"},
}

TRAINING_RANK_MULTIPLIERS: Dict[str, float] = {
    "S": 1.05,
    "A": 1.03,
    "B": 1.00,
    "C": 0.92,
}

JOCKEY_STAGE_BONUSES: Dict[str, Dict[str, float]] = {
    "ルメール": {"high_speed": 1.022, "long_dist": 1.022, "outer_smooth": 1.015, "heavy_track": 1.018},
    "C.ルメール": {"high_speed": 1.022, "long_dist": 1.022, "outer_smooth": 1.015, "heavy_track": 1.018},
    "川田": {"good_pos": 1.020, "inner_pocket": 1.018, "heavy_track": 1.018},
    "川田将雅": {"good_pos": 1.020, "inner_pocket": 1.018, "heavy_track": 1.018},
    "戸崎圭": {"outer_smooth": 1.018, "high_speed": 1.015},
    "戸崎圭太": {"outer_smooth": 1.018, "high_speed": 1.015},
    "武豊": {"pace_make": 1.022, "long_dist": 1.020, "heavy_track": 1.018},
    "坂井": {"front_keep": 1.020, "inner_pocket": 1.015},
    "坂井瑠星": {"front_keep": 1.020, "inner_pocket": 1.015},
    "横山典": {"pace_make": 1.020, "inner_pocket": 1.018, "heavy_track": 1.022},
    "横山典弘": {"pace_make": 1.020, "inner_pocket": 1.018, "heavy_track": 1.022},
    "横山武": {"front_keep": 1.016, "makuri": 1.018, "heavy_track": 1.018},
    "横山武史": {"front_keep": 1.016, "makuri": 1.018, "heavy_track": 1.018},
    "松山": {"outer_smooth": 1.015, "front_keep": 1.015, "heavy_track": 1.018},
    "松山弘平": {"outer_smooth": 1.015, "front_keep": 1.015, "heavy_track": 1.018},
    "岩田望": {"inner_pocket": 1.016, "high_speed": 1.015},
    "岩田望来": {"inner_pocket": 1.016, "high_speed": 1.015},
    "岩田康": {"inner_pocket": 1.022, "pace_make": 1.018, "heavy_track": 1.022},
    "岩田康誠": {"inner_pocket": 1.022, "pace_make": 1.018, "heavy_track": 1.022},
    "C.デムーロ": {"inner_pocket": 1.020, "high_speed": 1.018, "heavy_track": 1.022},
    "M.デムーロ": {"makuri": 1.020, "outer_smooth": 1.015, "heavy_track": 1.020},
    "丹内": {"makuri": 1.018, "front_keep": 1.015, "heavy_track": 1.018},
    "丹内祐次": {"makuri": 1.018, "front_keep": 1.015, "heavy_track": 1.018},
    "古川吉": {"makuri": 1.016, "outer_smooth": 1.015},
    "古川吉洋": {"makuri": 1.016, "outer_smooth": 1.015},
    "幸": {"front_keep": 1.015, "inner_pocket": 1.015, "heavy_track": 1.018},
    "幸英明": {"front_keep": 1.015, "inner_pocket": 1.015, "heavy_track": 1.018},
    "津村": {"front_keep": 1.015, "inner_pocket": 1.015},
    "津村明秀": {"front_keep": 1.015, "inner_pocket": 1.015},
    "菊沢": {"front_keep": 1.012, "outer_smooth": 1.012},
    "菊沢一樹": {"front_keep": 1.012, "outer_smooth": 1.012},
}


def get_first_corner_type(place_code: str, course_type: str, distance: int) -> str:
    if course_type == "芝":
        if (place_code == "05" and distance == 2000) or \
           (place_code == "06" and distance in [1600, 1800, 2000, 2500]) or \
           (place_code in ["08", "09"] and distance == 2000) or \
           (place_code == "07" and distance in [1400, 1600, 2000]) or \
           (place_code in ["01", "02", "03", "10"] and distance in [1700, 1800, 2000]):
            return "SHORT_1C"
        if (place_code == "05" and distance in [1400, 1600, 1800, 2400]) or \
           (place_code in ["08", "09"] and distance in [1600, 1800, 2200, 2400]) or \
           (place_code == "04" and distance in [1400, 1600, 1800, 2000, 2200]):
            return "LONG_1C"
    elif course_type == "ダ":
        if (place_code == "06" and distance == 1800) or \
           (place_code == "07" and distance == 1800) or \
           (place_code in ["01", "02", "03", "10"] and distance == 1700) or \
           (place_code in ["08", "09"] and distance == 1800):
            return "SHORT_1C"
        if (place_code == "05" and distance in [1400, 1600]) or \
           (place_code in ["08", "09"] and distance in [1200, 1400]):
            return "LONG_1C"
    return "NORMAL_1C"


def cached_get_html(url: str, headers: dict, timeout: float = 3.5, use_cache: bool = True) -> Optional[str]:
    if use_cache and url in html_response_cache:
        return html_response_cache[url]
    try:
        time.sleep(0.08)
        res = http_session.get(url, headers=headers, timeout=timeout)
        if res.status_code != 200:
            return None
        if "euc-jp" in res.text[:400].lower():
            res.encoding = "euc-jp"
        else:
            res.encoding = res.apparent_encoding
        text = res.text
        if use_cache and len(html_response_cache) < 120:
            html_response_cache[url] = text
        return text
    except Exception:
        return None


def safe_encode(encoder_name, value):
    if encoder_name not in encoders:
        return 0
    le = encoders[encoder_name]
    if value in le.classes_:
        return le.transform([value])[0]
    return 0


def parse_time_to_seconds(time_val):
    if time_val is None or time_val == '-' or time_val == '':
        return None
    s = str(time_val).strip()
    try:
        if ':' in s:
            parts = s.split(':')
            val = float(parts[0]) * 60.0 + float(parts[1])
        else:
            val = float(s)
        return val if val >= 40.0 else None
    except:
        return None


def is_plausible_race_time(time_str: str, distance: int) -> bool:
    sec = parse_time_to_seconds(time_str)
    if sec is None or distance <= 0:
        return False
    return (distance * 0.048) <= sec <= (distance * 0.088)


def format_seconds_to_time_str(sec_val: float) -> str:
    try:
        m = int(sec_val // 60)
        s = sec_val - (m * 60)
        return f"{m}:{s:04.1f}"
    except:
        return "-"


def parse_date_str(d_str: str) -> Optional[datetime]:
    if not d_str:
        return None
    s = str(d_str).strip().replace('.', '/').replace('-', '/')
    m = re.search(r'(20\d{2})/(\d{1,2})/(\d{1,2})', s)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except:
            return None
    return None


def normalize_date_str(d_str: str) -> str:
    """日付フォーマットを YYYY/MM/DD に統一し、DB突合時の重複を防止"""
    dt = parse_date_str(d_str)
    if dt is not None:
        return dt.strftime("%Y/%m/%d")
    return ""


def sort_records_chronologically(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not records or len(records) <= 1:
        return records
    indexed = []
    for idx, r in enumerate(records):
        dt = parse_date_str(str(r.get("date", "")))
        has_date = 1 if dt is not None else 0
        ts = dt.timestamp() if dt is not None else float(idx)
        indexed.append((has_date, ts, idx, r))
    indexed.sort(key=lambda x: (x[0], x[1], x[2]))
    return [x[3] for x in indexed]


def extract_target_race_date(shutuba_html: str) -> Optional[datetime]:
    title_m = re.search(r'<title>(.*?)</title>', shutuba_html, re.IGNORECASE | re.DOTALL)
    if title_m:
        t_str = title_m.group(1)
        d_m = re.search(r'(20\d{2})年\s*(\d{1,2})月\s*(\d{1,2})日', t_str)
        if d_m:
            try:
                return datetime(int(d_m.group(1)), int(d_m.group(2)), int(d_m.group(3)))
            except:
                pass
    return None


def extract_course_rail_info(shutuba_html: str) -> tuple[str, str]:
    m_rail = re.search(r'(?<![A-Za-z0-9])([A-DＡ-Ｄ])コース', shutuba_html)
    if m_rail:
        rail_char = m_rail.group(1).translate(str.maketrans('ＡＢＣＤ', 'ABCD'))
        if rail_char == 'A':
            return 'A', '🌱 仮柵: Aコース（内ラチ最内・イン好位および標準状態）'
        elif rail_char == 'B':
            return 'B', '🌱 仮柵: Bコース（Aから3m外移動・傷んだイン保護で好位抜け出し有利）'
        elif rail_char == 'C':
            return 'C', '🌱 仮柵: Cコース（Aから6m外移動・中枠〜外目の差しが届きやすい傾向）'
        elif rail_char == 'D':
            return 'D', '🌱 仮柵: Dコース（Aから9m外移動・直線外持ち出しの持続差し警戒）'
    return '', ''


def get_expected_standard_time(c_stats: dict, course_type: str, distance: int) -> float:
    std_t = c_stats.get('standard_time')
    if std_t is not None:
        try:
            val = float(std_t)
            if val > 30.0:
                return val
        except:
            pass
    sec_per_meter = 0.0595 if course_type == "芝" else 0.0620
    return round(distance * sec_per_meter, 1)


def infer_class_factor(record: dict) -> float:
    """ASCII英数字境界を使い、日本語と密着した 'アイルランGII' 等も正確にクラス判定"""
    raw_name = str(record.get('race_name', '')).strip()
    raw_grade = str(record.get('grade', '')).strip()

    if '未勝利' in raw_name or '新馬' in raw_name:
        return 0.58
    if '1勝' in raw_name or '500万' in raw_name:
        return 0.68
    if '2勝' in raw_name or '1000万' in raw_name:
        return 0.78
    if '3勝' in raw_name or '1600万' in raw_name:
        return 0.88

    if re.search(r'(?<![A-Za-z0-9])(?:GIII|G3)(?![A-Za-z0-9])', raw_name):
        return 1.04
    if re.search(r'(?<![A-Za-z0-9])(?:GII|G2)(?![A-Za-z0-9])', raw_name):
        return 1.12
    if re.search(r'(?<![A-Za-z0-9])(?:GI|G1)(?![A-Za-z0-9])', raw_name):
        return 1.22
    if re.search(r'(?<![A-Za-z0-9])(?:L|OP)(?![A-Za-z0-9])', raw_name):
        return 0.94

    g3_keywords = [
        '共同通信', 'きさらぎ', '京成杯', 'シンザン', 'フェアリー',
        'クイーンC', '毎日杯', 'フラワーC', 'ファルコン', 'アーリントン', 'ラジオNIKKEI',
        'レパード', 'ユニコーン', '新潟記念', '小倉記念', '七夕賞', 'エプソム',
        'みやこS', '武蔵野S', 'デイリー杯', '福島記念', '小倉牝馬', 'チャレンジC', 'ターコイズ', 'メシドール'
    ]
    g2_keywords = [
        '神戸新聞', 'セントライト', '京都新聞', '青葉賞', '弥生賞',
        'スプリングS', 'ローズS', '紫苑S', 'フローラS', 'チューリップ', '毎日王冠',
        '京都大賞典', 'オールカマー', '札幌記念', '日経賞', '阪神大賞典', '日経新春',
        '金鯱賞', '東スポ杯', 'アルゼンチン', 'アイルラン', '府中牝馬', 'スワンS', '富士S'
    ]
    g1_keywords = [
        '優駿', 'ダービー', '皐月賞', '菊花賞', '桜花賞', '秋華賞',
        '天皇賞', '有馬記念', '宝塚記念', 'ジャパンC', 'ジャパンカップ', 'ホープフル',
        '朝日杯', '阪神JF', 'NHKマイル', '安田記念', 'マイルCS', 'スプリンターズ',
        '高松宮記念', 'ヴィクトリア', 'エリザベス女王', '大阪杯', 'フェブラリー', 'チャンピオンズ',
        'ムーランドロンシャン', 'ジャックルマロワ', '凱旋門', 'クイーンアン', '香港マイル', 'ドバイターフ'
    ]

    for kw in g3_keywords:
        if kw in raw_name:
            return 1.04
    for kw in g2_keywords:
        if kw in raw_name:
            return 1.12
    for kw in g1_keywords:
        if kw in raw_name:
            return 1.22

    if 'class_factor' in record and record['class_factor'] is not None:
        try:
            return float(record['class_factor'])
        except:
            pass

    if raw_grade in ['G3', 'GIII']:
        return 1.04
    if raw_grade in ['G2', 'GII']:
        return 1.12
    if raw_grade in ['G1', 'GI']:
        return 1.22
    if raw_grade in ['3勝']:
        return 0.88
    if raw_grade in ['2勝']:
        return 0.78
    if raw_grade in ['1勝']:
        return 0.68
    if raw_grade in ['OP', 'L']:
        return 0.94

    if 'ステークス' in raw_name or '賞' in raw_name or '特別' in raw_name or 'S' in raw_name or 'T' in raw_name:
        return 0.88
    return 0.72


def infer_margin_seconds(record: dict) -> float:
    """着差の安全弁: 15.0秒超の異常値（上り3F混入など）を弾き、正常な着差のみ採用"""
    if 'margin' in record and record['margin'] is not None:
        try:
            val = float(record['margin'])
            if 0.0 <= val <= 15.0:
                return val
        except:
            pass
    try:
        rank = float(record.get('rank', 8.0))
        if rank <= 1.0: return 0.0
        elif rank <= 2.0: return 0.15
        elif rank <= 3.0: return 0.25
        elif rank <= 5.0: return 0.45
        elif rank <= 8.0: return 0.75
        else: return 1.25
    except:
        return 0.75


def get_active_horse_records(bamei_str: str) -> List[Dict[str, Any]]:
    if bamei_str in runtime_enriched_db and runtime_enriched_db[bamei_str]:
        return sort_records_chronologically(runtime_enriched_db[bamei_str])
    raw_recs = horse_history_db.get(bamei_str, {}).get('race_records', [])
    return sort_records_chronologically(raw_recs)


def get_horse_pedigree_info(bamei_str: str) -> Dict[str, str]:
    if bamei_str in runtime_pedigree_db and (runtime_pedigree_db[bamei_str].get("sire") or runtime_pedigree_db[bamei_str].get("bms")):
        return runtime_pedigree_db[bamei_str]
    if bamei_str in KNOWN_HORSE_PEDIGREE:
        return KNOWN_HORSE_PEDIGREE[bamei_str]
    db_entry = horse_history_db.get(bamei_str, {})
    if isinstance(db_entry, dict):
        sire = str(db_entry.get('sire', db_entry.get('father', db_entry.get('父', '')))).strip()
        bms = str(db_entry.get('bms', db_entry.get('mother_father', db_entry.get('母父', '')))).strip()
        if sire or bms:
            return {"sire": sire, "bms": bms}
    return {"sire": "", "bms": ""}


def calc_single_pci(course_str, time_val, up_val):
    try:
        if str(course_str).startswith("99_"):
            return None
        m = re.search(r'(\d{3,4})', str(course_str))
        if not m: return None
        dist = int(m.group(1))
        if dist <= 600: return None
        sec = parse_time_to_seconds(time_val)
        up = float(up_val)
        if sec is None or not (dist * 0.048 <= sec <= dist * 0.088): return None
        if up <= 30.0 or up >= 45.0 or sec <= up: return None
        first_3f_equiv = ((sec - up) / (dist - 600.0)) * 600.0
        pci = (first_3f_equiv / up) * 50.0
        if 35.0 <= pci <= 70.0: return round(pci, 1)
        return None
    except:
        return None


def estimate_horse_early_3f_speed(bamei_str: str, target_distance: int = 2000) -> float:
    records = get_active_horse_records(bamei_str)[-5:]
    if not records:
        return 35.8

    early_3f_estimates = []
    weights = []
    for idx, r in enumerate(records):
        try:
            c_str = str(r.get('course', ''))
            if c_str.startswith("99_"):
                continue
            m_d = re.search(r'(\d{3,4})', c_str)
            if not m_d:
                continue
            dist = int(m_d.group(1))
            if dist <= 800:
                continue
            sec = parse_time_to_seconds(r.get('time'))
            up = float(r.get('up', 0))
            if sec is None or not (dist * 0.048 <= sec <= dist * 0.088):
                continue
            if up <= 30.0 or up >= 45.0 or sec <= up:
                continue

            base_first_3f = ((sec - up) / (dist - 600.0)) * 600.0
            dist_diff_offset = np.clip((target_distance - dist) * 0.0011, -0.85, 0.85)

            passing = str(r.get('passing', ''))
            first_corner = 6
            if passing and passing != '-':
                p_nums = [int(x) for x in passing.split('-') if x.strip().isdigit()]
                if p_nums:
                    first_corner = p_nums[0]

            if first_corner <= 2:
                pos_adj = -0.28
            elif first_corner <= 4:
                pos_adj = -0.10
            else:
                pos_adj = (first_corner - 5) * 0.08

            est_val = base_first_3f + float(dist_diff_offset) + pos_adj
            if 32.5 <= est_val <= 39.5:
                early_3f_estimates.append(est_val)
                weights.append(1.8 if idx >= len(records) - 2 else 1.0)
        except:
            continue

    if not early_3f_estimates:
        return 35.8
    return round(float(np.average(early_3f_estimates, weights=weights)), 2)


def evaluate_physique_and_load_balance(
    bamei_str: str,
    bataijuu_val: float,
    kinryou_val: float,
    cond_override_str: str,
    course_type: str,
    track_cond: str,
    cushion_val: float,
    place_code: str
) -> tuple[float, List[str]]:
    weight = float(bataijuu_val) if bataijuu_val and bataijuu_val > 350 else 476.0
    kinryou = float(kinryou_val) if kinryou_val and kinryou_val > 45 else 55.0
    try:
        cond_mult = float(cond_override_str or "1.00")
    except:
        cond_mult = 1.00

    load_ratio = kinryou / weight
    v_meta = VENUE_META.get(place_code, {"slope": "FLAT"})
    is_steep_slope = (v_meta.get("slope") == "STEEP")
    is_wet_turf = (course_type == "芝") and ((track_cond in ["稍", "重", "不"]) or (cushion_val <= 8.9))
    is_power_stage = (course_type == "ダ") or is_wet_turf or is_steep_slope

    mult = 1.000
    badges: List[str] = []

    if weight <= 444.0 and load_ratio >= 0.124:
        mult *= 0.972
        badges.append(f"⚠️小柄・斤量負担注意({int(weight)}kg/{kinryou:.1f}kg)")
    elif weight <= 436.0 and is_wet_turf and track_cond in ["重", "不"]:
        mult *= 0.976
        badges.append(f"⚠️小柄・道悪パワー負荷注意({int(weight)}kg)")

    if weight >= 496.0 and cond_mult >= 0.99:
        if is_power_stage:
            mult *= 1.020 if weight >= 506.0 else 1.014
            stage_note = "道悪パワー" if is_wet_turf else ("急坂パワー" if is_steep_slope else "ダート馬格")
            badges.append(f"💪大型馬・{stage_note}優位◎({int(weight)}kg)")
        elif kinryou >= 58.0 and load_ratio <= 0.115:
            mult *= 1.012
            badges.append(f"💪大型馬・重斤量耐性○({int(weight)}kg)")

    records = get_active_horse_records(bamei_str)
    if records:
        last_kin = records[-1].get("kinryou")
        if last_kin is not None:
            try:
                prev_k = float(last_kin)
                if 48.0 <= prev_k <= 62.0:
                    k_diff = round(kinryou - prev_k, 1)
                    if k_diff <= -1.5:
                        mult *= 1.016
                        badges.append(f"🪶前走比斤量減◎({prev_k:.1f}➔{kinryou:.1f}kg)")
                    elif k_diff >= 1.5 and weight < 486.0:
                        mult *= 0.982
                        badges.append(f"⚠️前走比斤量増注意({prev_k:.1f}➔{kinryou:.1f}kg)")
            except:
                pass

    return round(mult, 3), badges


def evaluate_distance_range_and_shift(
    bamei_str: str, target_distance: int, stamina_index: float, expected_pace: str
) -> tuple[float, List[str], str]:
    records = get_active_horse_records(bamei_str)
    if not records:
        return 1.000, [], ""

    good_dists: List[int] = []
    all_dists: List[int] = []
    dist_perf_scores: Dict[int, float] = {}
    last_dist = None
    last_rank = 99.0

    proven_2200_plus_graded = False
    lost_g1_g2_at_2000_plus = False
    non_core_good_cnt = 0
    core_good_cnt = 0

    for idx, r in enumerate(records):
        c_str = str(r.get('course', ''))
        m_d = re.search(r'(\d{3,4})', c_str)
        if not m_d:
            continue
        d_val = int(m_d.group(1))
        all_dists.append(d_val)
        try:
            rk = float(r.get('rank', 99))
        except:
            rk = 99.0
        mg = infer_margin_seconds(r)
        cf = infer_class_factor(r)

        is_good = (rk <= 3.0) or (mg <= 0.35) or (cf >= 1.12 and rk <= 5.0 and mg <= 0.40)
        if is_good:
            good_dists.append(d_val)
            # 着差キャップを導入し、ベスト距離スコアの異常マイナスを防止
            perf = cf - (min(mg, 2.0) * 0.15) + (0.04 if rk == 1.0 else 0.0)
            if d_val not in dist_perf_scores or perf > dist_perf_scores[d_val]:
                dist_perf_scores[d_val] = perf

            if d_val >= 2200 and cf >= 1.04 and (rk <= 3.0 or mg <= 0.35):
                proven_2200_plus_graded = True

            if d_val % 400 != 0:
                non_core_good_cnt += 1
            else:
                core_good_cnt += 1
        else:
            if d_val >= 2000 and cf >= 1.12 and rk >= 4.0 and mg >= 0.35:
                lost_g1_g2_at_2000_plus = True

        if idx == len(records) - 1:
            last_dist = d_val
            last_rank = rk

    if not good_dists:
        return 1.000, [], ""

    min_best = min(good_dists)
    max_best = max(good_dists)
    avg_best = float(np.mean(good_dists))
    peak_dist = max(dist_perf_scores.items(), key=lambda x: x[1])[0] if dist_perf_scores else int(round(avg_best / 100.0) * 100)

    range_str = f"{min_best}m" if min_best == max_best else f"{min_best}〜{max_best}m"
    mult = 1.000
    badges: List[str] = []

    if min_best - 100 <= target_distance <= max_best + 100:
        best_dist_label = f"📏適性:{range_str}(ベスト{peak_dist}m◎)"
    elif target_distance > max_best + 100:
        best_dist_label = f"📏適性:{range_str}(ベスト{peak_dist}m/今回+{target_distance - max_best}m)"
    else:
        best_dist_label = f"📏適性:{range_str}(ベスト{peak_dist}m/今回-{min_best - target_distance}m)"

    badges.append(best_dist_label)

    if last_dist is not None and last_rank >= 4.0:
        was_out_of_range = (last_dist > max_best + 180) or (last_dist < min_best - 180)
        now_in_best_range = (min_best - 100 <= target_distance <= max_best + 100) and (target_distance in good_dists or abs(target_distance - peak_dist) <= 150)
        if was_out_of_range and now_in_best_range and len(good_dists) >= 2:
            mult *= 1.030
            badges.append(f"🎯ベスト距離替わり◎({range_str}実績)")

    if target_distance >= 2200:
        if proven_2200_plus_graded:
            mult *= 1.022
            badges.append("🛡️2200m+重賞好走実績◎(スタミナ裏付け)")
        elif max_best <= 2000 and len(all_dists) >= 3:
            ext_m = target_distance - max_best
            if ext_m >= 400:
                mult *= 0.960 if stamina_index < 2.2 else 0.978
                badges.append(f"⚠️距離延長・スタミナ注意(実績〜{max_best}m)")
            elif ext_m >= 200 and (peak_dist <= 1800 or lost_g1_g2_at_2000_plus or stamina_index < 2.0):
                mult *= 0.978
                badges.append(f"⚠️距離長め注意(ベスト{peak_dist}m・2200m+未実証)")
    else:
        if target_distance < min_best - 200 and avg_best >= 2100:
            if expected_pace not in ["H_MAEKUZURE", "H"]:
                mult *= 0.970
                badges.append(f"⚠️距離短縮・追走忙し(適性{min_best}m〜)")
        elif target_distance > max_best + 250 and len(all_dists) >= 3:
            if stamina_index <= 1.2 or max_best <= 1600:
                mult *= 0.965
                badges.append(f"⚠️距離延長・スタミナ注意(実績〜{max_best}m)")

    total_good = non_core_good_cnt + core_good_cnt
    if (target_distance % 400 != 0) and non_core_good_cnt >= 2 and total_good >= 2:
        if (non_core_good_cnt / float(total_good)) >= 0.65:
            mult *= 1.016
            badges.append(f"🎯非根幹距離巧者◎(好走{non_core_good_cnt}回)")

    return round(mult, 3), badges, best_dist_label


def evaluate_course_turn_and_slope_aptitude(
    bamei_str: str, target_place_code: str, target_course_type: str, target_distance: int
) -> tuple[float, List[str]]:
    records = get_active_horse_records(bamei_str)
    if not records:
        return 1.000, []

    target_meta = VENUE_META.get(target_place_code, {"name": "東京", "turn": "LEFT", "slope": "LONG_SLOPE", "size": "LARGE"})
    target_turn = target_meta["turn"]
    target_slope = target_meta["slope"]
    target_venue_name = target_meta["name"]

    same_stage_good = 0
    same_turn_runs = 0
    same_turn_good = 0
    same_turn_bad_non_g1 = 0
    opp_turn_runs = 0
    opp_turn_good = 0

    steep_good = 0
    flat_down_good = 0

    for r in records:
        c_str = str(r.get('course', ''))
        parts = c_str.split('_')
        if len(parts) < 3:
            continue
        p_code, c_type, dist_s = parts[0], parts[1], parts[2]
        if p_code == "99" or c_type != target_course_type or not dist_s.isdigit():
            continue
        dist_val = int(dist_s)
        v_meta = VENUE_META.get(p_code)
        if not v_meta:
            continue

        try:
            rk = float(r.get('rank', 99))
        except:
            rk = 99.0
        mg = infer_margin_seconds(r)
        cf = infer_class_factor(r)

        is_good_run = (rk <= 3.0) or (mg <= 0.35) or (cf >= 1.12 and rk <= 5.0 and mg <= 0.45)
        is_clear_loss = (rk >= 6.0 and mg >= 0.60 and cf <= 1.04)

        if p_code == target_place_code and abs(dist_val - target_distance) <= 100 and is_good_run:
            same_stage_good += 1

        if v_meta["turn"] == target_turn:
            same_turn_runs += 1
            if is_good_run:
                same_turn_good += 1
            elif is_clear_loss:
                same_turn_bad_non_g1 += 1
        else:
            opp_turn_runs += 1
            if is_good_run:
                opp_turn_good += 1

        if is_good_run:
            if v_meta["slope"] == "STEEP":
                steep_good += 1
            elif v_meta["slope"] in ["DOWN_FLAT", "FLAT"]:
                flat_down_good += 1

    mult = 1.000
    badges: List[str] = []

    if same_stage_good >= 2:
        mult *= 1.030
        badges.append(f"🏟️{target_venue_name}{target_distance}mリピーター◎(好走{same_stage_good}回)")
    elif same_stage_good == 1:
        mult *= 1.012

    same_turn_rate = (same_turn_good / float(same_turn_runs)) if same_turn_runs > 0 else 0.0
    opp_turn_rate = (opp_turn_good / float(opp_turn_runs)) if opp_turn_runs > 0 else 0.0

    is_turn_specialist = (
        same_turn_runs >= 3
        and same_turn_good >= 2
        and same_turn_rate >= 0.60
        and (same_turn_good > opp_turn_good or (opp_turn_runs >= 2 and same_turn_rate >= opp_turn_rate + 0.15))
    )
    if is_turn_specialist:
        mult *= 1.018
        turn_lbl = "左回り巧者(サウスポー)◎" if target_turn == "LEFT" else "右回り巧者◎"
        badges.append(f"🔄{turn_lbl}({same_turn_good}/{same_turn_runs}好走)")
    elif same_turn_runs >= 3 and same_turn_good == 0 and same_turn_bad_non_g1 >= 3 and opp_turn_good >= 2:
        mult *= 0.975
        turn_warn = "左回り" if target_turn == "LEFT" else "右回り"
        badges.append(f"⚠️{turn_warn}実績劣勢(0/{same_turn_runs}好走)")

    if target_slope in ["DOWN_FLAT", "FLAT"] and flat_down_good >= 2 and steep_good == 0:
        mult *= 1.018
        badges.append("⛰️平坦・下り坂コース巧者◎")
    elif target_slope == "STEEP" and steep_good >= 2:
        mult *= 1.018
        badges.append("💪急坂パワーコース巧者◎")

    return round(mult, 3), badges


def evaluate_rebound_and_class_transition(
    bamei_str: str,
    target_distance: int,
    odds_val: float,
    target_track_cond: str = "良",
    cushion_val: float = 9.5,
    expected_pace: str = "M_JIRIKI"
) -> tuple[float, List[str]]:
    records = get_active_horse_records(bamei_str)
    if not records:
        return 1.000, []

    last_r = records[-1]
    try:
        last_rk = float(last_r.get('rank', 99))
    except:
        last_rk = 99.0
    last_mg = infer_margin_seconds(last_r)
    last_cf = infer_class_factor(last_r)
    last_ag_rk = int(last_r.get('agari_rank', 99))
    last_cond = str(last_r.get('cond', '良'))
    last_pci = calc_single_pci(last_r.get('course', ''), last_r.get('time', ''), last_r.get('up', ''))

    passing = str(last_r.get('passing', ''))
    p_nums = [int(x) for x in passing.split('-') if x.strip().isdigit()] if passing and passing != '-' else []
    last_4c = p_nums[-1] if p_nums else 8

    has_good_firm_run = False
    for r in records[:-1]:
        try:
            cnd = str(r.get('cond', '良'))
            rk = float(r.get('rank', 99))
            mg = infer_margin_seconds(r)
            up_v = float(r.get('up', 99.0))
            if cnd == '良' and (rk <= 3.0 or mg <= 0.35 or up_v <= 34.0):
                has_good_firm_run = True
                break
        except:
            continue

    mult = 1.000
    badges: List[str] = []

    if last_rk >= 4.0:
        if target_track_cond == "良" and cushion_val >= 9.0 and last_cond in ["稍", "重", "不"] and has_good_firm_run:
            mult *= 1.030
            badges.append(f"🔄☀️良馬場替わり・見直し特注◎(前走{last_cond}馬場度外視)")

        if last_pci is not None and last_pci >= 51.8 and (last_ag_rk <= 2 or last_mg <= 0.45):
            mult *= 1.032
            badges.append("🔄前走スロー脚余し・巻き返し特注◎")
        elif last_pci is not None and last_pci <= 48.0 and last_4c <= 4:
            mult *= 1.028
            badges.append("🔄前走ハイペース先行潰れ・見直し◎")
        elif last_cf >= 1.04 and last_mg <= 0.45:
            mult *= 1.025
            badges.append("🛡️前走重賞僅差・巻き返し圏内◎")
    else:
        if last_rk == 1.0 and last_cf <= 0.78 and last_mg <= 0.10 and 0 < odds_val <= 5.5:
            mult *= 0.978
            badges.append("⚠️昇級初戦・前走辛勝(過信禁物)")

        if last_pci is not None and last_pci >= 52.3 and last_4c <= 2 and last_ag_rk >= 4:
            if expected_pace not in ["S_YOIDON", "S"] and last_cf <= 1.12:
                mult *= 0.978
                badges.append("⚠️前走スロー前恵まれ注意(ペース強化)")

    return round(mult, 3), badges


def evaluate_direct_matchups(bamei_list: List[str]) -> Dict[str, tuple[float, str]]:
    result_map: Dict[str, tuple[float, str]] = {b: (1.000, "") for b in bamei_list}
    race_buckets: Dict[str, List[Dict[str, Any]]] = {}

    for bamei in bamei_list:
        recs = get_active_horse_records(bamei)[-4:]
        for r in recs:
            d_str = normalize_date_str(str(r.get("date", "")))
            c_str = str(r.get("course", "")).strip()
            r_name = normalize_race_title(str(r.get("race_name", "")))
            if d_str and c_str:
                key = f"{d_str}_{c_str}"
            elif r_name and not is_generic_class_race_name(r_name) and c_str:
                key = f"NAMED_{r_name}_{c_str}"
            else:
                continue

            try:
                rk = float(r.get("rank", 99))
            except:
                rk = 99.0
            mg = infer_margin_seconds(r)
            race_buckets.setdefault(key, []).append({
                "bamei": bamei,
                "rank": rk,
                "margin": mg,
                "race_name": r_name or c_str
            })

    wins_against: Dict[str, List[str]] = {b: [] for b in bamei_list}
    for key, entries in race_buckets.items():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda x: (x["rank"], x["margin"]))
        top_entry = entries[0]
        if top_entry["rank"] > 4.0:
            continue
        winner_b = top_entry["bamei"]
        for other in entries[1:]:
            if other["bamei"] == winner_b:
                continue
            rank_gap = other["rank"] - top_entry["rank"]
            margin_gap = other["margin"] - top_entry["margin"]
            if rank_gap >= 1.0 and (margin_gap >= 0.10 or rank_gap >= 2.0):
                if other["bamei"] not in wins_against[winner_b]:
                    wins_against[winner_b].append(other["bamei"])

    for bamei, beaten_list in wins_against.items():
        if beaten_list:
            cnt = len(beaten_list)
            mult = min(1.024, 1.015 + 0.004 * (cnt - 1))
            rival_str = beaten_list[0] if cnt == 1 else f"{beaten_list[0]}ら{cnt}頭"
            result_map[bamei] = (round(mult, 3), f"🤝直接対決先着優位◎(対{rival_str})")

    return result_map

# ====== ここまで main.py [Part 1/3] ======
# ====== main.py [Part 2/3] 近走横並びタイム差・6大バグ修正・Netkeiba規制恒久対策版 ======
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests

# --- Netkeiba規制（HTTP 400/403/429）恒久対策：レート制御・サーキットブレーカー・TTLキャッシュ ---
_NK_LAST_REQ_TS: float = 0.0
_NK_WAF_BLOCKED_UNTIL: float = 0.0
_NK_LAST_ERROR: str = ""
_NK_HTML_TTL_CACHE: Dict[str, Tuple[float, str]] = {}

_NK_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
]


def is_nk_waf_throttled() -> bool:
    return time.time() < _NK_WAF_BLOCKED_UNTIL


def _decode_nk_bytes(raw: bytes) -> str:
    head = raw[:1500].lower()
    if b"utf-8" in head or b"utf8" in head:
        return raw.decode("utf-8", errors="ignore")
    if b"euc-jp" in head or b"euc_jp" in head:
        return raw.decode("euc-jp", errors="ignore")
    try:
        return raw.decode("euc-jp")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="ignore")


def _build_nk_request_url(url: str) -> str:
    proxy_base = os.environ.get("NETKEIBA_PROXY_URL", "").strip()
    if not proxy_base:
        return url
    sep = "&" if "?" in proxy_base else "?"
    return f"{proxy_base}{sep}url={quote(url, safe='')}"


def cached_get_html(url: str, headers: dict, timeout: float = 4.0, use_cache: bool = True) -> Optional[str]:
    """
    Part 1/3 の cached_get_html を恒久対策版で上書き。
    ・URL種別ごとのTTLキャッシュ（出馬表3分 / 5走柱60分 / 結果30分）
    ・0.45秒インターバルのレート制御
    ・HTTP 400/403/429時のサーキットブレーカー（サブ通信を90秒間自動停止）
    ・取得失敗時の古いキャッシュ（stale cache）自動フォールバック
    ・環境変数 NETKEIBA_PROXY_URL による中継プロキシ対応
    """
    global _NK_LAST_REQ_TS, _NK_WAF_BLOCKED_UNTIL, _NK_LAST_ERROR

    now = time.time()
    is_shutuba = "shutuba.html" in url
    is_past = "shutuba_past.html" in url
    is_optional = (not is_shutuba) and (not is_past)

    if is_shutuba:
        ttl_sec = 180.0
    elif is_past:
        ttl_sec = 3600.0
    else:
        ttl_sec = 1800.0

    # 1. 有効期限内のキャッシュがあれば通信せず即返却
    cached_entry = _NK_HTML_TTL_CACHE.get(url)
    if use_cache and cached_entry is not None:
        saved_ts, saved_html = cached_entry
        if (now - saved_ts) <= ttl_sec:
            return saved_html

    # 2. サーキットブレーカー作動中はサブ通信をスキップして追い打ち連打を防止
    if is_optional and now < _NK_WAF_BLOCKED_UNTIL:
        if cached_entry is not None:
            return cached_entry[1]
        return None

    max_attempts = 3 if is_shutuba else (2 if is_past else 1)
    req_url = _build_nk_request_url(url)
    last_err = "応答なし"

    for attempt in range(max_attempts):
        # レート制御（最低0.45秒 + ジッター）
        wait_needed = 0.45 - (time.time() - _NK_LAST_REQ_TS)
        if wait_needed > 0:
            time.sleep(wait_needed + random.uniform(0.05, 0.15))
        if attempt > 0:
            time.sleep(1.2 * attempt + random.uniform(0.1, 0.4))

        req_headers = {
            "User-Agent": _NK_USER_AGENTS[(attempt + int(time.time())) % len(_NK_USER_AGENTS)],
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
            "Referer": "https://race.netkeiba.com/top/",
        }
        if headers and "User-Agent" in headers and attempt == 0:
            req_headers["User-Agent"] = headers["User-Agent"]

        try:
            _NK_LAST_REQ_TS = time.time()
            # 初回は既存セッション、リトライ時はクリーンな単発リクエストでCookie由来のWAF判定を回避
            if attempt == 0:
                res = http_session.get(req_url, headers=req_headers, timeout=max(timeout, 6.0))
            else:
                res = requests.get(req_url, headers=req_headers, timeout=max(timeout, 8.0))

            if res.status_code == 200:
                text = _decode_nk_bytes(res.content)
                if len(text) >= 500:
                    if len(_NK_HTML_TTL_CACHE) > 200:
                        oldest_k = min(_NK_HTML_TTL_CACHE.keys(), key=lambda k: _NK_HTML_TTL_CACHE[k][0])
                        _NK_HTML_TTL_CACHE.pop(oldest_k, None)
                    _NK_HTML_TTL_CACHE[url] = (time.time(), text)
                    if len(html_response_cache) < 120:
                        html_response_cache[url] = text
                    _NK_LAST_ERROR = ""
                    return text
                last_err = f"HTTP200だが本文不足({len(text)}B)"
            elif res.status_code in (400, 403, 429, 503):
                last_err = f"HTTP {res.status_code}"
                # WAF規制を検知したら90秒間サブ通信を自動停止
                _NK_WAF_BLOCKED_UNTIL = time.time() + 90.0
                if is_optional:
                    break
            else:
                last_err = f"HTTP {res.status_code}"
                break
        except Exception as e:
            last_err = type(e).__name__

    _NK_LAST_ERROR = last_err

    # 3. 通信失敗時でも古いキャッシュが残っていればフォールバック返却（午後ピーク対策）
    if cached_entry is not None:
        return cached_entry[1]
    if url in html_response_cache:
        return html_response_cache[url]
    return None


def _normalize_horse_name_key(name: str) -> str:
    s = str(name or "").strip()
    s = re.sub(r'^[BＢブリンカー\s ・\[\]\(\)（）]+', '', s)
    s = re.sub(r'[\s ・\[\]\(\)（）]+$', '', s)
    return s


def build_recent_race_level_index() -> Dict[Tuple[str, str], float]:
    """
    horse_history_db 全体から (日付, コース) ごとのメンバー濃度（横並びレベル補正値）を算出する。
    """
    level_map: Dict[Tuple[str, str], float] = {}
    try:
        race_groups: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        for bamei, h_obj in horse_history_db.items():
            if not isinstance(h_obj, dict):
                continue
            recs = h_obj.get("race_records", [])
            if not recs:
                continue
            vals = []
            for r in recs[-8:]:
                cf = infer_class_factor(r)
                mg = infer_margin_seconds(r)
                vals.append(float(np.clip(cf - min(mg, 2.0) * 0.14, 0.20, 1.22)))
            horse_rep = float(np.mean(sorted(vals, reverse=True)[:2])) if vals else 0.65

            for r in recs[-10:]:
                d_s = normalize_date_str(str(r.get("date", "")))
                c_s = str(r.get("course", ""))
                if d_s and c_s and not c_s.startswith("99_"):
                    race_groups[(d_s, c_s)].append(horse_rep)

        for key, reps in race_groups.items():
            if len(reps) < 3:
                continue
            top_reps = sorted(reps, reverse=True)[:5]
            avg_top = float(np.mean(top_reps))
            bonus = float(np.clip((avg_top - 0.92) * 0.28, -0.04, 0.07))
            level_map[key] = round(bonus, 4)
    except Exception:
        pass
    return level_map


RECENT_RACE_LEVEL_MAP: Dict[Tuple[str, str], float] = build_recent_race_level_index()


def evaluate_recent_field_relative_performance(
    horses_list: List[Any],
    target_race_date: Optional[datetime],
    target_course_type: str,
    target_distance: int
) -> Dict[str, Dict[str, Any]]:
    """
    【近走限定（直近5走 かつ 240日以内）】で今回の出走馬同士の横並び強さを数値化する。
    """
    if not horses_list:
        return {}

    anchor_dt = target_race_date
    if anchor_dt is None:
        latest_dts = []
        for h in horses_list:
            b_name = h.bamei if hasattr(h, "bamei") else h.get("bamei", "")
            for r in get_active_horse_records(b_name)[-3:]:
                dt = parse_date_str(str(r.get("date", "")))
                if dt is not None:
                    latest_dts.append(dt)
        anchor_dt = max(latest_dts) if latest_dts else datetime.now()

    MAX_RECENT_DAYS = 240
    recent_runs_by_horse: Dict[str, List[Dict[str, Any]]] = {}
    all_bameis: List[str] = []

    for h in horses_list:
        b_name = h.bamei if hasattr(h, "bamei") else h.get("bamei", "")
        if not b_name:
            continue
        all_bameis.append(b_name)
        recs = get_active_horse_records(b_name)
        filtered = []
        for r in reversed(recs):
            dt = parse_date_str(str(r.get("date", "")))
            if dt is not None and (anchor_dt - dt).days > MAX_RECENT_DAYS:
                continue
            filtered.append(r)
            if len(filtered) >= 5:
                break
        filtered.reverse()
        recent_runs_by_horse[b_name] = filtered

    n_h = len(all_bameis)
    idx_map = {b: i for i, b in enumerate(all_bameis)}

    race_entries: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for b_name, recs in recent_runs_by_horse.items():
        for run_idx, r in enumerate(recs):
            d_s = normalize_date_str(str(r.get("date", "")))
            c_s = str(r.get("course", ""))
            if not d_s or not c_s:
                continue
            m_d = re.search(r'(\d{3,4})', c_s)
            dist_v = float(m_d.group(1)) if m_d else 2000.0
            t_sec = parse_time_to_seconds(str(r.get("time", "")))
            if t_sec is not None and not is_plausible_race_time(str(r.get("time", "")), int(dist_v)):
                t_sec = None
            mg = infer_margin_seconds(r)
            dt = parse_date_str(d_s)
            days_ago = max(0, (anchor_dt - dt).days) if dt else 90
            recency_w = math.exp(-days_ago / 140.0) * (0.65 + 0.10 * run_idx)
            race_entries[(d_s, c_s)].append({
                "bamei": b_name,
                "is_target": True,
                "t_sec": t_sec,
                "margin": mg,
                "dist": dist_v,
                "weight": recency_w,
            })

    target_race_keys = set(race_entries.keys())
    for other_bamei, h_obj in horse_history_db.items():
        if other_bamei in idx_map or not isinstance(h_obj, dict):
            continue
        for r in h_obj.get("race_records", [])[-8:]:
            d_s = normalize_date_str(str(r.get("date", "")))
            c_s = str(r.get("course", ""))
            if (d_s, c_s) not in target_race_keys:
                continue
            m_d = re.search(r'(\d{3,4})', c_s)
            dist_v = float(m_d.group(1)) if m_d else 2000.0
            t_sec = parse_time_to_seconds(str(r.get("time", "")))
            if t_sec is not None and not is_plausible_race_time(str(r.get("time", "")), int(dist_v)):
                t_sec = None
            mg = infer_margin_seconds(r)
            race_entries[(d_s, c_s)].append({
                "bamei": other_bamei,
                "is_target": False,
                "t_sec": t_sec,
                "margin": mg,
                "dist": dist_v,
                "weight": 0.45,
            })

    A_rows = []
    b_vals = []
    w_vals = []
    direct_beaten_names: Dict[str, List[str]] = defaultdict(list)
    link_counts = np.zeros(n_h, dtype=float)

    def _pair_time_diff_2000m(e1: Dict[str, Any], e2: Dict[str, Any]) -> Optional[float]:
        dist = e1["dist"] if e1["dist"] > 0 else 2000.0
        scale = 2000.0 / dist
        if e1["t_sec"] is not None and e2["t_sec"] is not None:
            raw_diff = (e2["t_sec"] - e1["t_sec"]) * scale
        else:
            raw_diff = (e2["margin"] - e1["margin"]) * scale
        if abs(raw_diff) > 3.5:
            return None
        return float(np.clip(raw_diff, -1.25, 1.25))

    other_horse_perf: Dict[str, List[Tuple[int, float, float]]] = defaultdict(list)
    for (d_s, c_s), entries in race_entries.items():
        t_entries = [e for e in entries if e["is_target"]]
        o_entries = [e for e in entries if not e["is_target"]]

        for i in range(len(t_entries)):
            for j in range(i + 1, len(t_entries)):
                e1, e2 = t_entries[i], t_entries[j]
                diff_s = _pair_time_diff_2000m(e1, e2)
                if diff_s is None:
                    continue
                u1, u2 = idx_map[e1["bamei"]], idx_map[e2["bamei"]]
                row = np.zeros(n_h)
                row[u1] = 1.0
                row[u2] = -1.0
                w = min(e1["weight"], e2["weight"]) * 1.2
                A_rows.append(row)
                b_vals.append(diff_s)
                w_vals.append(w)
                link_counts[u1] += 1.0
                link_counts[u2] += 1.0
                if diff_s >= 0.05:
                    direct_beaten_names[e1["bamei"]].append(e2["bamei"])
                elif diff_s <= -0.05:
                    direct_beaten_names[e2["bamei"]].append(e1["bamei"])

        for te in t_entries:
            for oe in o_entries:
                diff_to = _pair_time_diff_2000m(te, oe)
                if diff_to is not None:
                    other_horse_perf[oe["bamei"]].append((idx_map[te["bamei"]], diff_to, te["weight"]))

    for o_name, perf_list in other_horse_perf.items():
        if len(perf_list) < 2:
            continue
        for i in range(len(perf_list)):
            for j in range(i + 1, len(perf_list)):
                u1, d1, w1 = perf_list[i]
                u2, d2, w2 = perf_list[j]
                if u1 == u2:
                    continue
                indirect_diff = float(np.clip(d1 - d2, -1.10, 1.10))
                row = np.zeros(n_h)
                row[u1] = 1.0
                row[u2] = -1.0
                w = min(w1, w2) * 0.42
                A_rows.append(row)
                b_vals.append(indirect_diff)
                w_vals.append(w)
                link_counts[u1] += 0.35
                link_counts[u2] += 0.35

    rel_sec_scores = np.zeros(n_h, dtype=float)
    if A_rows and n_h >= 2:
        A_mat = np.array(A_rows, dtype=float)
        b_vec = np.array(b_vals, dtype=float)
        W_diag = np.diag(w_vals)
        reg = np.eye(n_h) * 0.85
        lhs = A_mat.T @ W_diag @ A_mat + reg
        rhs = A_mat.T @ W_diag @ b_vec
        try:
            sol = np.linalg.solve(lhs, rhs)
            linked_mask = link_counts > 0
            if np.any(linked_mask):
                sol[linked_mask] -= np.mean(sol[linked_mask])
            rel_sec_scores = np.clip(sol, -1.10, 1.10)
        except Exception:
            rel_sec_scores = np.zeros(n_h, dtype=float)

    std_speed_scores: Dict[str, float] = {}
    for b_name in all_bameis:
        recs = recent_runs_by_horse.get(b_name, [])[-4:]
        run_ratings = []
        run_weights = []
        for r_i, r in enumerate(recs):
            c_s = str(r.get("course", ""))
            d_s = normalize_date_str(str(r.get("date", "")))
            cf = infer_class_factor(r)
            lvl_bonus = RECENT_RACE_LEVEL_MAP.get((d_s, c_s), 0.0)
            mg = infer_margin_seconds(r)
            m_d = re.search(r'(\d{3,4})', c_s)
            dist_v = float(m_d.group(1)) if m_d else 2000.0
            halons = max(5.0, dist_v / 200.0)

            adj_mg = min(max(mg, 0.0), 2.0) * (2000.0 / dist_v)
            base_r = (cf + lvl_bonus) - (adj_mg * 0.145)

            time_bonus = 0.0
            if not c_s.startswith("99_"):
                raw_t = str(r.get("time", ""))
                t_sec = parse_time_to_seconds(raw_t)
                if t_sec is not None and is_plausible_race_time(raw_t, int(dist_v)):
                    c_st = course_history_db.get(c_s, {})
                    c_type_r = "ダ" if "ダ" in c_s else "芝"
                    std_t = get_expected_standard_time(c_st, c_type_r, int(dist_v))
                    cond_r = str(r.get("cond", "良"))
                    cond_adj = 0.0
                    if c_type_r == "芝":
                        cond_adj = -0.8 if cond_r == "稍" else (-1.6 if cond_r in ["重", "不"] else 0.0)
                    else:
                        cond_adj = 0.4 if cond_r == "稍" else (0.9 if cond_r in ["重", "不"] else 0.0)

                    s_pci = calc_single_pci(c_s, raw_t, r.get("up", ""))
                    slow_adj = min(1.0, (s_pci - 51.5) * 0.20) if (s_pci is not None and s_pci >= 52.0) else 0.0

                    eff_t = t_sec + cond_adj - slow_adj
                    diff_per_f = (std_t - eff_t) / halons
                    time_bonus = float(np.clip(diff_per_f * 0.22, -0.05, 0.06))

            run_ratings.append(base_r + time_bonus)
            run_weights.append(0.60 + 0.13 * r_i)

        if run_ratings:
            std_speed_scores[b_name] = float(np.average(run_ratings, weights=run_weights))
        else:
            std_speed_scores[b_name] = 0.72

    valid_speeds = list(std_speed_scores.values())
    mean_spd = float(np.mean(valid_speeds)) if valid_speeds else 0.75

    results: Dict[str, Dict[str, Any]] = {}
    for i, b_name in enumerate(all_bameis):
        rel_s = float(rel_sec_scores[i])
        spd_diff_sec = (std_speed_scores[b_name] - mean_spd) * 2.4

        link_conf = min(1.0, link_counts[i] / 3.0)
        combined_sec_adv = (rel_s * (0.65 * link_conf)) + (spd_diff_sec * (1.0 - 0.50 * link_conf))
        combined_sec_adv = float(np.clip(combined_sec_adv, -0.85, 0.85))

        mult = round(float(np.clip(1.0 + combined_sec_adv * 0.068, 0.945, 1.060)), 3)

        beaten_uniq = list(dict.fromkeys(direct_beaten_names.get(b_name, [])))
        badge = ""
        if beaten_uniq and combined_sec_adv >= 0.12:
            if len(beaten_uniq) == 1:
                badge = f"🤝近走横並び優位◎(対{beaten_uniq[0]}・{combined_sec_adv:+.2f}s相当)"
            else:
                badge = f"🤝近走横並び優位◎(対{beaten_uniq[0]}ら{len(beaten_uniq)}頭・{combined_sec_adv:+.2f}s相当)"
        elif combined_sec_adv >= 0.22:
            badge = f"📊近走持ちタイム・濃度上位◎({combined_sec_adv:+.2f}s相当)"
        elif combined_sec_adv <= -0.28:
            badge = f"⚠️近走横並び指数劣勢({combined_sec_adv:+.2f}s相当)"

        results[b_name] = {
            "mult": mult,
            "badge": badge,
            "rel_sec": round(rel_s, 2),
            "combined_sec": round(combined_sec_adv, 2),
            "std_speed": round(std_speed_scores[b_name], 3),
        }

    return results


def evaluate_lap_gear_aptitude(
    bamei_str: str,
    course_type: str,
    target_distance: int,
    cushion_val: float,
    track_cond: str,
    expected_pace: str,
    req_up_sec: float = 34.8,
    power_score: float = 0.65,
    makuri_flag: bool = False
) -> tuple[float, str]:
    records = get_active_horse_records(bamei_str)[-6:]
    if not records:
        return 1.00, ""

    best_turf_up = 99.0
    agari_top2_cnt = 0
    sustained_good_runs = 0
    wet_turf_good_runs = 0
    wet_turf_bad_runs = 0
    wet_dirt_good_runs = 0
    tough_agari_good_runs = 0

    for r in records:
        try:
            c_str = str(r.get('course', ''))
            is_overseas = c_str.startswith("99_")
            rk = float(r.get('rank', 99))
            mg = infer_margin_seconds(r)
            cf = infer_class_factor(r)
            up_raw = r.get('up', 99.0)
            up_val = float(up_raw) if str(up_raw).replace('.', '', 1).isdigit() else 99.0
            ag_rk = int(r.get('agari_rank', 99))
            cnd = str(r.get('cond', '良'))
            pci_val = calc_single_pci(c_str, r.get('time', ''), r.get('up', ''))

            is_competitive_good = (rk <= 5.0 and mg <= 0.55) or (rk <= 3.0)

            if cnd in ['稍', '重', '不']:
                if rk <= 3.0 or mg <= 0.35 or (cf >= 1.12 and rk <= 5.0 and mg <= 0.45):
                    if 'ダ' in c_str:
                        wet_dirt_good_runs += 1
                    else:
                        wet_turf_good_runs += 1
                elif '芝' in c_str and rk >= 6.0 and mg >= 0.60 and cf <= 1.12:
                    wet_turf_bad_runs += 1

            if not is_overseas and 35.0 <= up_val <= 40.0 and (ag_rk <= 3 or rk <= 2.0) and (rk <= 4.0 or mg <= 0.35):
                tough_agari_good_runs += 1

            if not is_overseas and '芝' in c_str and 31.5 <= up_val <= 38.0 and is_competitive_good:
                if up_val < best_turf_up:
                    best_turf_up = up_val

            if not is_overseas and ag_rk in [1, 2] and is_competitive_good:
                agari_top2_cnt += 1

            if pci_val is not None and 46.5 <= pci_val <= 51.5 and (rk <= 3.0 or mg <= 0.25):
                sustained_good_runs += 1
        except:
            continue

    gear_mult = 1.00
    gear_label = ""

    if course_type == "ダ" and track_cond in ["稍", "重", "不"]:
        if wet_dirt_good_runs >= 2:
            gear_mult = 1.042
            gear_label = f"🌊ダート脚抜き高速巧者◎(道悪好走{wet_dirt_good_runs}回)"
        elif wet_dirt_good_runs == 1 or agari_top2_cnt >= 2:
            gear_mult = 1.022
            gear_label = "🌊湿ダート高速適性○"
    elif course_type == "芝" and (track_cond in ["稍", "重", "不"] or cushion_val <= 8.9):
        if wet_turf_good_runs >= 2 or (wet_turf_good_runs >= 1 and tough_agari_good_runs >= 1):
            gear_mult = 1.048 if track_cond in ["重", "不"] else 1.036
            gear_label = f"☔芝道悪巧者・パワーギア◎(道悪好走{wet_turf_good_runs}回)"
        elif wet_turf_good_runs == 1 or (tough_agari_good_runs >= 2 and wet_turf_bad_runs == 0):
            gear_mult = 1.028 if track_cond in ["重", "不"] else 1.020
            gear_label = "🌧️タフ馬場・消耗戦ギア○"
        elif sustained_good_runs >= 2 and wet_turf_bad_runs == 0:
            gear_mult = 1.018
            gear_label = "🔥L4F持続ロンスパ◎"
    else:
        is_fast_turf = (course_type == "芝" and track_cond == "良" and cushion_val >= 9.4)
        if is_fast_turf and best_turf_up <= 33.4:
            gear_mult = 1.032 if agari_top2_cnt >= 1 else 1.022
            gear_label = f"⚡極限瞬発ギア◎(好走時最高上り{best_turf_up:.1f}秒)"
        elif course_type == "芝" and best_turf_up <= 33.8 and agari_top2_cnt >= 2:
            gear_mult = 1.020
            gear_label = f"⚡鋭伸ギア○(上り上位{agari_top2_cnt}回)"
        elif course_type == "芝" and 34.4 <= best_turf_up < 90.0 and best_turf_up >= req_up_sec + 0.35 and power_score >= 0.68:
            if expected_pace in ["S_YOIDON", "S"]:
                gear_mult = 0.960
                gear_label = f"⚠️早仕掛け必須(最高上り{best_turf_up:.1f}秒・ヨーイドンキレ負け注意)"
            elif expected_pace in ["S_LONSPA", "M_LONSPA", "H_MAEKUZURE"] or makuri_flag:
                gear_mult = 1.028
                gear_label = f"🔥早仕掛け・ロンスパ合致◎(持続力勝負型)"
            else:
                gear_label = f"⏱️早仕掛け持続型(最高上り{best_turf_up:.1f}秒)"
        elif sustained_good_runs >= 2 and expected_pace in ["S_LONSPA", "M_LONSPA", "H_MAEKUZURE", "M_JIRIKI"]:
            gear_mult = 1.022
            gear_label = "🔥L4F持続ロンスパ◎"

    return gear_mult, gear_label


def evaluate_box_in_and_lead_risk(
    wakuban_val: float,
    umaban_val: float,
    kyakushitsu_val: float,
    odds_val: float,
    kinryou_val: float,
    stage1_rank: int,
    stage1_gap_to_2nd: float,
    total_horses: int,
    all_horses_early_info: List[Dict[str, Any]],
    course_type: str,
    distance: int,
    cushion_val: float,
    track_cond: str = "良",
    fav_closer_skew: bool = False,
    first_corner_type: str = "NORMAL_1C",
    avg_kinryou: float = 55.5
) -> tuple[float, List[str], str]:
    waku = int(round(float(wakuban_val)))
    umaban = int(round(float(umaban_val)))
    kyaku = int(round(float(kyakushitsu_val)))
    odds = float(odds_val) if odds_val else 10.0
    kinryou = float(kinryou_val) if kinryou_val else avg_kinryou

    is_dominant_lone_leader = (stage1_rank == 1 and stage1_gap_to_2nd >= 3.0)
    is_wet_dirt = (course_type == "ダ" and track_cond in ["稍", "重", "不"])

    my_early_info = next((x for x in all_horses_early_info if x["umaban"] == umaban), None)
    my_early_3f = my_early_info["early_3f"] if my_early_info else 35.8

    outer_front_runners = sum(
        1 for x in all_horses_early_info
        if x["umaban"] > umaban and x["kyakushitsu"] <= 2 and x["early_3f"] <= my_early_3f + 0.3
    )
    total_nige_horses = [x for x in all_horses_early_info if x["kyakushitsu"] == 1]
    total_front_horses = [x for x in all_horses_early_info if x["kyakushitsu"] <= 2]

    is_front_scarce_or_skewed = fav_closer_skew or (len(total_front_horses) <= max(3, total_horses // 4))

    tactical_mult = 1.000
    badges: List[str] = []
    risk_level = "NONE"

    if kyaku == 1:
        faster_or_equal_nige = [
            x for x in total_nige_horses
            if x["umaban"] != umaban and x["early_3f"] <= my_early_3f + 0.25
        ]
        if len(total_nige_horses) == 1 or len(faster_or_equal_nige) == 0:
            if is_wet_dirt:
                tactical_mult *= 1.045
                badges.append("🌊ダート脚抜き高速・単騎逃げ◎")
            else:
                tactical_mult *= 1.038 if is_front_scarce_or_skewed else 1.025
                badges.append("🚀単騎ハナ濃厚・セーフティリード◎" if is_front_scarce_or_skewed else "🚀単騎ハナ濃厚◎")
        elif len(faster_or_equal_nige) >= 2:
            if is_dominant_lone_leader:
                tactical_mult *= 0.992
                badges.append("🛡️1強地力(同型多数も克服圏)")
            else:
                tactical_mult *= 0.972
                badges.append("⚡ハナ競り合い消耗注意")
                risk_level = "PACE_PRESSURE"

    elif kyaku == 2:
        if is_wet_dirt and my_early_3f <= 35.3:
            tactical_mult *= 1.032
            badges.append("🌊ダート脚抜き高速・先行押し切り◎")
        elif waku <= 5 and outer_front_runners <= 2 and my_early_3f <= 35.5:
            tactical_mult *= 1.028 if is_front_scarce_or_skewed else 1.015
            badges.append("🎯好位先手スムーズ○")
        elif is_front_scarce_or_skewed:
            tactical_mult *= 1.025
            if odds >= 7.0:
                badges.append("🔥前残り警戒穴(人気馬後方牽制)")
            else:
                badges.append("🔥好位セーフティリード◎")

        if distance >= 2000 and (kinryou - avg_kinryou) <= -1.0 and odds >= 6.0:
            tactical_mult *= 1.016
            if "🔥前残り警戒穴(人気馬後方牽制)" not in badges:
                badges.append("🔥軽斤量×好位粘り込み警戒")

    if first_corner_type == "SHORT_1C" and total_horses >= 12:
        if waku >= 7:
            if kyaku <= 2:
                if is_dominant_lone_leader:
                    tactical_mult *= 0.992
                    badges.append("🛡️1強地力(初角短・外枠も克服圏)")
                else:
                    tactical_mult *= 0.974
                    badges.append("⚠️初角短・外枠先行ロス注意")
            else:
                if is_dominant_lone_leader:
                    tactical_mult *= 0.994
                    badges.append("🛡️1強地力(外回しロス克服圏)")
                else:
                    tactical_mult *= 0.976
                    badges.append("⚠️初角短・大外距離ロス注意")
        elif waku <= 4 and kyaku <= 2 and outer_front_runners <= 2:
            tactical_mult *= 1.018
            badges.append("🎯初角短・内枠ロスなし好位◎")
    elif first_corner_type == "LONG_1C" and total_horses >= 13:
        if waku >= 6 and kyaku <= 2 and my_early_3f <= 35.6:
            tactical_mult *= 1.014
            badges.append("🟢初角長・外枠スムーズ先行○")

    is_crowded_field = (total_horses >= 14)
    is_inner_trap_zone = (waku <= 3) or (waku == 4 and kyaku >= 3 and total_horses >= 15)

    if is_crowded_field and is_inner_trap_zone:
        if kyaku >= 3 and outer_front_runners >= 3:
            if is_dominant_lone_leader:
                tactical_mult *= 0.992
                badges.append("🛡️1強地力(内枠包まれ克服圏)")
                risk_level = "PROTECTED_STRONG"
            elif stage1_rank <= 5 or odds <= 10.0:
                tactical_mult *= 0.968 if waku <= 2 else 0.975
                badges.append("🚨多頭数イン包まれ警戒")
                risk_level = "HIGH_BOX_RISK"
            else:
                badges.append("💡内枠イン突き穴候補")

        elif kyaku == 2 and waku <= 2 and outer_front_runners >= 4:
            if is_dominant_lone_leader:
                tactical_mult *= 0.994
                badges.append("🛡️1強地力(最内包囲網も突破圏)")
                risk_level = "PROTECTED_STRONG"
            elif stage1_rank <= 4 or odds <= 6.0:
                tactical_mult *= 0.978
                badges.append("⚠️内枠包まれ・仕掛け遅れ注意")
                risk_level = "MOD_BOX_RISK"

    if is_crowded_field and waku >= 6 and kyaku >= 2 and stage1_rank <= 3 and first_corner_type != "SHORT_1C":
        tactical_mult *= 1.015
        badges.append("🟢外枠スムーズ加速◎(包まれ回避)")

    return round(tactical_mult, 3), badges, risk_level


WORLD_TOP_JOCKEY_BONUSES: Dict[str, Dict[str, float]] = {
    "バルザロ": {"base_elite": 1.022, "high_speed": 1.030, "long_dist": 1.032, "heavy_track": 1.030, "inner_pocket": 1.028, "outer_smooth": 1.028},
    "ムーア":   {"base_elite": 1.024, "high_speed": 1.032, "long_dist": 1.034, "heavy_track": 1.032, "inner_pocket": 1.030, "outer_smooth": 1.030},
    "モレイラ": {"base_elite": 1.024, "high_speed": 1.032, "long_dist": 1.030, "heavy_track": 1.030, "inner_pocket": 1.034, "outer_smooth": 1.028},
    "ビュイッ": {"base_elite": 1.020, "high_speed": 1.028, "long_dist": 1.030, "heavy_track": 1.028, "inner_pocket": 1.025, "outer_smooth": 1.028},
    "レーン":   {"base_elite": 1.020, "high_speed": 1.030, "long_dist": 1.028, "heavy_track": 1.026, "inner_pocket": 1.026, "outer_smooth": 1.028},
    "スミヨン": {"base_elite": 1.020, "high_speed": 1.028, "long_dist": 1.030, "heavy_track": 1.028, "inner_pocket": 1.028, "outer_smooth": 1.026},
    "Cデム":    {"base_elite": 1.020, "high_speed": 1.028, "long_dist": 1.028, "heavy_track": 1.026, "inner_pocket": 1.028, "outer_smooth": 1.026},
    "Ｃデム":   {"base_elite": 1.020, "high_speed": 1.028, "long_dist": 1.028, "heavy_track": 1.026, "inner_pocket": 1.028, "outer_smooth": 1.026},
    "マーカン": {"base_elite": 1.015, "high_speed": 1.022, "long_dist": 1.024, "heavy_track": 1.026, "inner_pocket": 1.022, "outer_smooth": 1.024},
    "マクドナ": {"base_elite": 1.020, "high_speed": 1.028, "long_dist": 1.028, "heavy_track": 1.026, "inner_pocket": 1.026, "outer_smooth": 1.028},
    "デットー": {"base_elite": 1.018, "high_speed": 1.026, "long_dist": 1.028, "heavy_track": 1.024, "inner_pocket": 1.026, "outer_smooth": 1.026},
    "ギュイヨ": {"base_elite": 1.016, "high_speed": 1.022, "long_dist": 1.026, "heavy_track": 1.026, "inner_pocket": 1.022, "outer_smooth": 1.022},
    "バシュロ": {"base_elite": 1.015, "high_speed": 1.020, "long_dist": 1.024, "heavy_track": 1.024, "inner_pocket": 1.022, "outer_smooth": 1.022},
}


def evaluate_overseas_g1_aptitude(bamei_str: str) -> tuple[float, float, List[str], bool]:
    records = get_active_horse_records(bamei_str)[-6:]
    if not records:
        return 1.000, 1.000, [], False

    overseas_cnt = 0
    jra_cnt = 0
    overseas_g1_wins = 0
    overseas_g1_top3 = 0
    overseas_graded_good = 0

    for r in records:
        c_str = str(r.get("course", ""))
        is_ov = c_str.startswith("99_")
        if is_ov:
            overseas_cnt += 1
        else:
            jra_cnt += 1

        if not is_ov:
            continue

        try:
            rk = float(r.get("rank", 99))
        except:
            rk = 99.0

        cf = infer_class_factor(r)
        grade_s = str(r.get("grade", "")).upper()
        rname_s = str(r.get("race_name", ""))
        is_g1 = (grade_s in ["G1", "GI"]) or (cf >= 1.20) or bool(re.search(r"(?<![A-Za-z0-9])(?:G1|GI)(?![A-Za-z0-9])", rname_s))

        if is_g1:
            if rk <= 1.0:
                overseas_g1_wins += 1
                overseas_g1_top3 += 1
            elif rk <= 3.0:
                overseas_g1_top3 += 1
        elif cf >= 1.04 and rk <= 3.0:
            overseas_graded_good += 1

    total_c = overseas_cnt + jra_cnt
    is_foreign_trained = (overseas_cnt >= 1 and jra_cnt == 0) or (total_c >= 3 and (overseas_cnt / float(total_c)) >= 0.60)
    if not is_foreign_trained:
        return 1.000, 1.000, [], False

    badges: List[str] = []
    if overseas_g1_wins >= 2:
        badges.append(f"🌍海外G1複数覇者({overseas_g1_wins}勝・JRA未計測補填◎)")
        return 1.055, 1.105, badges, True
    if overseas_g1_wins == 1:
        badges.append("🌍海外G1覇者(JRA未計測補填◎)")
        return 1.045, 1.085, badges, True
    if overseas_g1_top3 >= 1:
        badges.append("🌍海外G1好走馬(JRA未計測補填○)")
        return 1.028, 1.055, badges, True
    if overseas_graded_good >= 1:
        badges.append("🌍海外重賞好走(JRA未計測補填)")
        return 1.012, 1.028, badges, True

    return 1.000, 1.000, [], True


def evaluate_jockey_stage_synergy(
    kishu_name: str,
    wakuban: int,
    kyakushitsu: int,
    distance: int,
    cushion_val: float,
    makuri_flag: bool,
    track_cond: str = "良"
) -> tuple[float, str]:
    clean_k = re.sub(r'[▲△☆◇★\s\.・．]', '', str(kishu_name or ""))
    prof = None
    is_world_top = False

    for k_key, k_val in WORLD_TOP_JOCKEY_BONUSES.items():
        if k_key in clean_k:
            prof = k_val
            is_world_top = True
            break

    if not prof:
        for k_key, k_val in JOCKEY_STAGE_BONUSES.items():
            if k_key in clean_k:
                prof = k_val
                break

    if not prof:
        return 1.000, ""

    mult = float(prof.get("base_elite", 1.000))
    notes = []
    if (track_cond in ["稍", "重", "不"] or cushion_val <= 8.9) and "heavy_track" in prof:
        mult = max(mult, prof["heavy_track"])
        notes.append("道悪エスコート◎")
    if distance >= 2400 and "long_dist" in prof:
        mult = max(mult, prof["long_dist"])
        notes.append("長距離手腕◎")
    if cushion_val >= 9.5 and track_cond == "良" and "high_speed" in prof:
        mult = max(mult, prof["high_speed"])
        notes.append("高速馬場手腕◎")
    if wakuban <= 3 and "inner_pocket" in prof:
        mult = max(mult, prof["inner_pocket"])
        notes.append("イン捌き◎")
    if wakuban >= 6 and kyakushitsu >= 3 and "outer_smooth" in prof:
        mult = max(mult, prof["outer_smooth"])
        notes.append("外エスコート◎")
    if kyakushitsu == 1 and "pace_make" in prof:
        mult = max(mult, prof["pace_make"])
        notes.append("逃げペース配分◎")
    if makuri_flag and "makuri" in prof:
        mult = max(mult, prof["makuri"])
        notes.append("まくり仕掛け◎")

    if not notes and is_world_top:
        notes.append("世界的名手◎")

    label = f"🏇{notes[0]}" if notes else ""
    return round(mult, 3), label


def format_clean_race_And_grade(raw_rname: str, grade_s: str, default_label: str) -> str:
    if not raw_rname:
        return default_label

    clean_name = re.sub(r'\((?:G1|G2|G3|GI|GII|GIII|OP|L)\)$', '', raw_rname).strip()

    has_embedded_class = bool(
        re.search(
            r'(?:(?<![A-Za-z0-9])(?:GIII|GII|GI|G1|G2|G3|L|OP)(?![A-Za-z0-9])|3勝|2勝|1勝|1600万|1000万|500万|未勝利|新馬)',
            clean_name
        )
    )
    if has_embedded_class:
        return clean_name

    if grade_s and grade_s not in clean_name:
        return f"{clean_name}({grade_s})"
    return clean_name


def build_horse_history_details(bamei_str: str, place_dict: Dict[str, str]) -> List[Dict[str, str]]:
    records = get_active_horse_records(bamei_str)[-5:]
    history_details = []
    for r in reversed(records):
        course_raw = str(r.get('course', '99_芝_1600'))
        parts = course_raw.split('_')
        p_code = parts[0] if len(parts) >= 1 else '99'
        c_type = parts[1] if len(parts) >= 2 else '芝'
        dist = parts[2] if len(parts) >= 3 else '1600'

        if p_code in place_dict:
            place = place_dict[p_code]
        else:
            place = str(r.get('place_name', '')).strip() or "海外/地方"

        cond_str = str(r.get('cond', '良'))

        raw_rname = str(r.get('race_name', '')).strip()
        grade_s = str(r.get('grade', '')).strip()
        distance_label = f"{place}{c_type}{dist}m({cond_str})"
        default_display = f"{place} {c_type}{dist}m ({cond_str})"

        display_race_name = format_clean_race_And_grade(raw_rname, grade_s, default_display)

        raw_time_str = str(r.get('time', '-')).strip()
        dist_i = int(dist) if dist.isdigit() else 1600
        if raw_time_str != '-' and not is_plausible_race_time(raw_time_str, dist_i):
            raw_time_str = "-"

        single_pci = calc_single_pci(course_raw, raw_time_str, r.get('up', ''))
        rank_num = r.get('rank', 99)
        try:
            rank_str = f"{int(float(rank_num))}着"
        except:
            rank_str = "-"

        up_raw = str(r.get('up', '-')).strip()
        up_str = f"{up_raw}秒" if (up_raw not in ['-', '', 'None'] and p_code != '99') else "-"

        history_details.append({
            "date": str(r.get('date', '')),
            "race_name": display_race_name,
            "distance": distance_label,
            "rank": rank_str,
            "time": raw_time_str,
            "up": up_str,
            "passing": str(r.get('passing', '-')),
            "pci": f"{single_pci}" if single_pci is not None else "-"
        })
    return history_details


def normalize_race_title(raw_title: str) -> str:
    if not raw_title:
        return ""
    s = str(raw_title)
    s = re.split(r'[|｜]', s)[0]
    s = re.sub(r'出馬表.*$', '', s)
    s = re.sub(r'結果・払戻.*$', '', s)
    s = re.sub(r'データ分析.*$', '', s)
    s = re.sub(r'第\d+回\s*', '', s)
    s = s.replace('（', '(').replace('）', ')')
    s = s.translate(str.maketrans('０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ', '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
    s = re.sub(r'\((?:G1|G2|G3|GI|GII|GIII|J\.G1|J\.G2|J\.G3|L|OP)\)', '', s, flags=re.IGNORECASE)
    s = re.sub(r'【.*?】', '', s)
    s = re.sub(r'\s+', '', s).strip()
    return s


def is_generic_class_race_name(clean_name: str) -> bool:
    if not clean_name:
        return True
    generic_keywords = ['新馬', '未勝利', '1勝クラス', '2勝クラス', '3勝クラス', '500万下', '1000万下', '1600万下', 'オープン']
    return any(kw in clean_name for kw in generic_keywords)


def is_same_race_series(target_clean: str, cand_clean: str) -> bool:
    if not target_clean or not cand_clean:
        return False
    if target_clean == cand_clean:
        return True
    if "天皇賞" in target_clean or "天皇賞" in cand_clean:
        if ("春" in target_clean) != ("春" in cand_clean): return False
        if ("秋" in target_clean) != ("秋" in cand_clean): return False
        return "天皇賞" in target_clean and "天皇賞" in cand_clean

    def _canon(name: str) -> str:
        return (
            name.replace('チャンピオンシップ', 'CS')
            .replace('チャンピオンS', 'CS')
            .replace('チャンピオンズC', 'チャンピオンズ')
            .replace('ステークス', 'S')
            .replace('カップ', 'C')
            .replace('トロフィー', 'T')
            .replace('記念', '')
            .replace('賞', '')
        )

    t_short = _canon(target_clean)
    c_short = _canon(cand_clean)
    if t_short and c_short and (t_short == c_short or t_short in c_short or c_short in t_short):
        return True
    return False


def extract_html_race_metadata(html_text: str) -> tuple[str, Optional[str], Optional[int]]:
    title_str = ""
    m_rname = re.search(r'<div[^>]*class="[^"]*RaceName[^"]*"[^>]*>(.*?)</div>', html_text, re.IGNORECASE | re.DOTALL)
    if m_rname:
        title_str = re.sub(r'<[^>]*>', '', m_rname.group(1)).strip()
    if not title_str:
        m_h1 = re.search(r'<h1[^>]*>(.*?)</h1>', html_text, re.IGNORECASE | re.DOTALL)
        if m_h1:
            title_str = re.sub(r'<[^>]*>', '', m_h1.group(1)).strip()
    if not title_str:
        m_title = re.search(r'<title>(.*?)</title>', html_text, re.IGNORECASE | re.DOTALL)
        if m_title:
            title_str = re.sub(r'<[^>]*>', '', m_title.group(1)).strip()

    clean_title = normalize_race_title(title_str)
    c_type = None
    dist_val = None

    m_rd1 = re.search(r'<div[^>]*class="[^"]*RaceData01[^"]*"[^>]*>(.*?)</div>', html_text, re.IGNORECASE | re.DOTALL)
    rd1_text = re.sub(r'<[^>]*>', ' ', m_rd1.group(1)) if m_rd1 else html_text

    m_td = re.search(r'(芝|ダート|ダ|障害|障)\s*(?:右|左|直|外|内|\s|・)*?(\d{3,4})\s*m', rd1_text)
    if not m_td and rd1_text != html_text:
        m_td = re.search(r'(芝|ダート|ダ|障害|障)\s*(?:右|左|直|外|内|\s|・)*?(\d{3,4})\s*m', html_text)
    if m_td:
        raw_t = m_td.group(1)
        c_type = 'ダ' if raw_t in ['ダート', 'ダ'] else ('障' if raw_t in ['障害', '障'] else '芝')
        dist_val = int(m_td.group(2))
    return clean_title, c_type, dist_val


def parse_race_result_benchmark_from_html(
    html_text: str,
    label_prefix: str,
    expected_course_type: Optional[str] = None,
    expected_distance: Optional[int] = None,
    expected_race_name: Optional[str] = None,
    strict_validation: bool = False
) -> Optional[Dict[str, Any]]:
    if not html_text or ("HorseList" not in html_text and "race_table_01" not in html_text):
        return None

    cand_clean_title, cand_course_type, cand_distance = extract_html_race_metadata(html_text)
    target_clean_title = normalize_race_title(expected_race_name or "")
    is_named_race = not is_generic_class_race_name(target_clean_title)

    if strict_validation:
        if expected_course_type and cand_course_type and expected_course_type != cand_course_type:
            return None
        if is_named_race and target_clean_title and cand_clean_title:
            if not is_same_race_series(target_clean_title, cand_clean_title):
                return None
            if expected_distance and cand_distance and abs(expected_distance - cand_distance) > 400:
                return None
        else:
            if expected_distance and cand_distance and expected_distance != cand_distance:
                return None

    rows = re.findall(r'<tr[^>]*class="[^"]*HorseList[^"]*"[^>]*>(.*?)</tr>', html_text, re.DOTALL | re.IGNORECASE)
    if not rows:
        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', html_text, re.DOTALL | re.IGNORECASE)

    top3_list = []
    for row in rows:
        tds = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
        if len(tds) < 8:
            continue
        rank_str = re.sub(r'<[^>]*>', '', tds[0]).strip()
        if not rank_str.isdigit():
            continue
        rk = int(rank_str)
        if rk < 1 or rk > 3:
            continue

        umaban = 0
        if len(tds) >= 3:
            u_cand = re.sub(r'<[^>]*>', '', tds[2]).strip()
            if u_cand.isdigit():
                umaban = int(u_cand)

        bamei = ""
        b_m = re.search(r'<span[^>]*class="[^"]*Horse_Name[^"]*"[^>]*>(.*?)</span>', row, re.IGNORECASE | re.DOTALL)
        if not b_m:
            b_m = re.search(r'<a[^>]*href="[^"]*horse/\d+[^"]*"[^>]*>(.*?)</a>', row, re.IGNORECASE | re.DOTALL)
        if b_m:
            bamei = re.sub(r'<[^>]*>', '', b_m.group(1)).strip()

        row_clean = re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', row)).strip()
        time_str = "-"
        m_tm = re.search(r'(\d:\d{2}\.\d)', row_clean)
        if m_tm:
            time_str = m_tm.group(1)

        passing_str = "-"
        p_m = re.search(r'<td[^>]*class="[^"]*PassageRate[^"]*"[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
        if p_m:
            p_cand = re.sub(r'<[^>]*>', '', p_m.group(1)).strip()
            if p_cand:
                passing_str = p_cand
        if passing_str == "-":
            m_ps = re.search(r'\b(\d{1,2}(?:-\d{1,2})+)\b', row_clean)
            if m_ps:
                passing_str = m_ps.group(1)

        up_str = "-"
        for td_cell in reversed(tds[7:]):
            c_txt = re.sub(r'<[^>]*>', '', td_cell).strip()
            if re.match(r'^(3[0-9]\.\d|4[0-5]\.\d)$', c_txt):
                up_str = c_txt
                break

        top3_list.append({
            "rank": rk,
            "umaban": umaban,
            "bamei": bamei or f"{umaban}番",
            "time": time_str,
            "up": up_str,
            "passing": passing_str
        })
        if len(top3_list) >= 3:
            break

    if not top3_list:
        return None

    top3_list.sort(key=lambda x: x["rank"])
    winner_time = top3_list[0]["time"] if top3_list else "-"
    if winner_time == "-":
        return None

    if expected_distance:
        win_sec = parse_time_to_seconds(winner_time)
        if win_sec is not None:
            if not (expected_distance * 0.052 <= win_sec <= expected_distance * 0.075):
                return None

    year_m = re.search(r'(20\d{2})年', html_text)
    year_str = f"{year_m.group(1)}年" if year_m else label_prefix
    display_label = f"{label_prefix} [{cand_clean_title}]" if (cand_clean_title and cand_clean_title not in label_prefix) else label_prefix

    return {
        "label": display_label,
        "year_label": year_str,
        "winner_time": winner_time,
        "winner_bamei": top3_list[0]["bamei"],
        "winner_umaban": top3_list[0]["umaban"],
        "top3": top3_list
    }


def fetch_reference_race_benchmarks(
    race_id: str,
    headers: dict,
    c_stats: dict,
    course_type: str,
    distance: int,
    race_name: str = "",
    start_ts: float = 0.0
) -> Dict[str, Any]:
    """
    規制対策スリム化版：最大3回までの探索に抑え、WAF規制検知時は即コース基準値へフォールバック。
    """
    current_year_bench = None
    prev_year_bench = None

    if not is_nk_waf_throttled():
        cur_html = cached_get_html(
            f"https://race.netkeiba.com/race/result.html?race_id={race_id}",
            headers, timeout=3.5
        )
        if cur_html:
            current_year_bench = parse_race_result_benchmark_from_html(
                cur_html,
                f"今年度確定 ({race_id[:4]}年)",
                expected_course_type=course_type,
                expected_distance=distance,
                expected_race_name=race_name,
                strict_validation=False
            )

    if (
        not is_nk_waf_throttled()
        and len(race_id) == 12
        and race_id.isdigit()
        and (start_ts == 0.0 or (time.time() - start_ts) < 10.0)
    ):
        prev_year = int(race_id[:4]) - 1
        place_code = race_id[4:6]
        kai_num = int(race_id[6:8])
        day_num = int(race_id[8:10])
        r_num = int(race_id[10:12])

        cand_ids: List[str] = []

        def _add_cand(cid: str):
            if cid and cid not in cand_ids:
                cand_ids.append(cid)

        # 1. data_list.html から最有力1〜2件だけ拾う
        data_html = cached_get_html(
            f"https://race.netkeiba.com/race/data_list.html?race_id={race_id}",
            headers, timeout=3.0
        )
        if data_html:
            found_ids = re.findall(rf'\b({prev_year}\d{{8}})\b', data_html)
            exact_r_ids = [fid for fid in found_ids if fid[4:6] == place_code and int(fid[10:12]) == r_num]
            same_place_ids = [fid for fid in found_ids if fid[4:6] == place_code]
            for fid in exact_r_ids + same_place_ids:
                _add_cand(fid)

        # 2. 規則生成は同日・±2日（土日ズレ）のみに絞る
        for d_diff in [0, 2, -2]:
            adj_day = day_num + d_diff
            if 1 <= adj_day <= 12:
                _add_cand(f"{prev_year}{place_code}{kai_num:02d}{adj_day:02d}{r_num:02d}")

        # 連打防止のため最大3件まで探索
        for cid in cand_ids[:3]:
            if is_nk_waf_throttled() or (start_ts > 0.0 and (time.time() - start_ts) > 12.0):
                break
            p_html = cached_get_html(
                f"https://race.netkeiba.com/race/result.html?race_id={cid}",
                headers, timeout=2.5
            )
            if p_html:
                parsed_p = parse_race_result_benchmark_from_html(
                    p_html,
                    f"前年実績 ({prev_year}年)",
                    expected_course_type=course_type,
                    expected_distance=distance,
                    expected_race_name=race_name,
                    strict_validation=True
                )
                if parsed_p:
                    prev_year_bench = parsed_p
                    break

    std_sec = get_expected_standard_time(c_stats, course_type, distance)
    std_time_str = format_seconds_to_time_str(std_sec)
    top3_up_list = c_stats.get('top3_up', [])
    avg_up_str = f"{float(np.mean(top3_up_list)):.1f}" if top3_up_list else "34.8"

    fallback_bench = {
        "label": f"同舞台コース基準値 ({course_type}{distance}m)",
        "year_label": "コース統計平均",
        "winner_time": std_time_str,
        "winner_bamei": "同舞台平均",
        "winner_umaban": 0,
        "top3": [
            {"rank": 1, "umaban": 0, "bamei": "1着平均目安", "time": std_time_str, "up": avg_up_str, "passing": "-"},
            {"rank": 2, "umaban": 0, "bamei": "2着平均目安", "time": "-", "up": avg_up_str, "passing": "-"},
            {"rank": 3, "umaban": 0, "bamei": "3着平均目安", "time": "-", "up": avg_up_str, "passing": "-"},
        ]
    }

    primary_bench = current_year_bench or prev_year_bench or fallback_bench
    return {
        "is_finished_race": current_year_bench is not None,
        "primary": primary_bench,
        "current_year": current_year_bench,
        "prev_year": prev_year_bench or fallback_bench
    }


def extract_pedigree_from_row(row_html: str, bamei: str) -> Dict[str, str]:
    sire = ""
    bms = ""
    db_entry = horse_history_db.get(bamei, {})
    if isinstance(db_entry, dict):
        sire = str(db_entry.get('sire', db_entry.get('father', db_entry.get('父', '')))).strip()
        bms = str(db_entry.get('bms', db_entry.get('mother_father', db_entry.get('母父', '')))).strip()

    first_past_pos = row_html.find('class="Past')
    info_chunk = row_html[:first_past_pos] if first_past_pos != -1 else row_html

    if not sire:
        m_h1 = re.search(r'<div[^>]*class="[^"]*Horse01[^"]*"[^>]*>(.*?)</div>', info_chunk, re.IGNORECASE | re.DOTALL)
        if m_h1:
            cand = re.sub(r'<[^>]*>', '', m_h1.group(1)).strip()
            if cand and cand != bamei:
                sire = cand

    if not bms:
        m_h3 = re.search(r'<div[^>]*class="[^"]*(?:Horse03|Horse04)[^"]*"[^>]*>(.*?)</div>', info_chunk, re.IGNORECASE | re.DOTALL)
        if m_h3:
            c3 = re.sub(r'<[^>]*>', '', m_h3.group(1)).strip()
            m_paren = re.search(r'[（\(]([^）\)]+)[）\)]', c3)
            if m_paren:
                bms = m_paren.group(1).strip()

    clean_info = re.sub(r'<[^>]*>', ' ', info_chunk)
    bamei_pos = clean_info.find(bamei)
    if bamei_pos != -1:
        before_bamei = clean_info[:bamei_pos]
        after_bamei = clean_info[bamei_pos + len(bamei):]
        if not sire:
            for s_name in SIRE_APTITUDE_DB.keys():
                if s_name in before_bamei:
                    sire = s_name
                    break
        if not bms:
            for s_name in SIRE_APTITUDE_DB.keys():
                if s_name in after_bamei:
                    bms = s_name
                    break

    if bamei in KNOWN_HORSE_PEDIGREE:
        if not sire:
            sire = KNOWN_HORSE_PEDIGREE[bamei].get("sire", "")
        if not bms:
            bms = KNOWN_HORSE_PEDIGREE[bamei].get("bms", "")

    return {"sire": sire, "bms": bms}


def fetch_and_merge_shutuba_past(
    race_id: str,
    headers: dict,
    bamei_list: List[str],
    umaban_to_bamei: Optional[Dict[int, str]] = None
) -> tuple[bool, int]:
    place_map_rev = {'札幌':'01', '函館':'02', '福島':'03', '新潟':'04', '東京':'05', '中山':'06', '中京':'07', '京都':'08', '阪神':'09', '小倉':'10'}
    enriched_horse_count = 0
    norm_to_exact: Dict[str, str] = {}

    for bamei in bamei_list:
        norm_to_exact[_normalize_horse_name_key(bamei)] = bamei
        base_recs = copy.deepcopy(horse_history_db.get(bamei, {}).get('race_records', []))
        for r in base_recs:
            if r.get("margin") is not None:
                try:
                    mv = float(r["margin"])
                    if mv < 0.0 or mv > 15.0:
                        r["margin"] = None
                except:
                    r["margin"] = None
        runtime_enriched_db[bamei] = sort_records_chronologically(base_recs)
        if bamei in KNOWN_HORSE_PEDIGREE and bamei not in runtime_pedigree_db:
            runtime_pedigree_db[bamei] = copy.deepcopy(KNOWN_HORSE_PEDIGREE[bamei])

    try:
        url = f"https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}"
        past_html = cached_get_html(url, headers, timeout=6.0)
        if not past_html or ("Past" not in past_html and "HorseList" not in past_html):
            return False, 0

        rows = re.findall(r'<tr[^>]*class="[^"]*HorseList[^"]*"[^>]*>(.*?)</tr>', past_html, re.DOTALL | re.IGNORECASE)
        for row in rows:
            raw_bamei = ""
            b_m = re.search(r'<a[^>]*href="[^"]*horse/\d+[^"]*"[^>]*>(.*?)</a>', row, re.IGNORECASE | re.DOTALL)
            if not b_m:
                b_m = re.search(r'<span[^>]*class="[^"]*HorseName[^"]*"[^>]*>(.*?)</span>', row, re.IGNORECASE | re.DOTALL)
            if not b_m:
                b_m = re.search(r'<div[^>]*class="[^"]*Horse02[^"]*"[^>]*>(.*?)</div>', row, re.IGNORECASE | re.DOTALL)
            if b_m:
                raw_bamei = re.sub(r'<[^>]*>', '', b_m.group(1)).strip()

            bamei = ""
            if raw_bamei in runtime_enriched_db:
                bamei = raw_bamei
            else:
                norm_k = _normalize_horse_name_key(raw_bamei)
                if norm_k in norm_to_exact:
                    bamei = norm_to_exact[norm_k]

            if not bamei and umaban_to_bamei:
                u_m = re.search(r'<td[^>]*class="[^"]*Umaban[^"]*"[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
                if not u_m:
                    u_m = re.search(r'<td[^>]*class="[^"]*Waku[^"]*"[^>]*>.*?</td>\s*<td[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
                if u_m:
                    u_s = re.sub(r'<[^>]*>', '', u_m.group(1)).strip()
                    if u_s.isdigit() and int(u_s) in umaban_to_bamei:
                        bamei = umaban_to_bamei[int(u_s)]

            if not bamei or bamei not in runtime_enriched_db:
                continue

            ped_info = extract_pedigree_from_row(row, bamei)
            if ped_info.get("sire") or ped_info.get("bms"):
                runtime_pedigree_db[bamei] = ped_info

            past_tds = re.findall(r'<td[^>]*class="[^"]*Past[^"]*"[^>]*>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
            if not past_tds:
                continue

            parsed_recent = []
            for p_html in reversed(past_tds):
                p_text = re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', p_html)).strip()
                if not p_text or len(p_text) < 10:
                    continue

                date_str = ""
                m_date = re.search(r'(20\d{2}[./]\d{1,2}[./]\d{1,2})', p_text)
                if m_date:
                    date_str = normalize_date_str(m_date.group(1))

                place_code = "99"
                raw_place_name = ""
                m_data01 = re.search(r'<div[^>]*class="[^"]*Data01[^"]*"[^>]*>(.*?)</div>', p_html, re.IGNORECASE | re.DOTALL)
                d1_text = re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', m_data01.group(1))).strip() if m_data01 else ""

                if d1_text:
                    for p_name, p_c in place_map_rev.items():
                        if p_name in d1_text:
                            place_code = p_c
                            raw_place_name = p_name
                            break
                    if place_code == "99":
                        m_ov = re.search(r'20\d{2}[./]\d{1,2}[./]\d{1,2}\s+([^\s\d]+)', d1_text)
                        if m_ov:
                            raw_place_name = m_ov.group(1).strip()
                else:
                    m_ov = re.search(r'20\d{2}[./]\d{1,2}[./]\d{1,2}\s+([^\s\d]+)', p_text)
                    if m_ov:
                        cand_place = m_ov.group(1).strip()
                        for p_name, p_c in place_map_rev.items():
                            if p_name in cand_place:
                                place_code = p_c
                                raw_place_name = p_name
                                break
                        if place_code == "99":
                            raw_place_name = cand_place

                rank_val = None
                m_rk = re.search(r'<span[^>]*class="[^"]*Num[^"]*"[^>]*>\s*(\d{1,2})\s*</span>', p_html, re.IGNORECASE)
                if m_rk:
                    rank_val = float(m_rk.group(1))
                else:
                    m_rk2 = re.search(r'20\d{2}[./]\d{1,2}[./]\d{1,2}\s+\S+\s+(\d{1,2})\b', p_text)
                    if m_rk2:
                        rank_val = float(m_rk2.group(1))
                if rank_val is None:
                    continue

                race_title = ""
                m_rname = re.search(r'<div[^>]*class="[^"]*Data02[^"]*"[^>]*>(.*?)</div>', p_html, re.IGNORECASE | re.DOTALL)
                if m_rname:
                    race_title = re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', m_rname.group(1)).strip())

                grade_str = ""
                check_str = f"{race_title} {p_text}"
                if "3勝" in check_str or "1600万" in check_str:
                    grade_str = "3勝"
                elif "2勝" in check_str or "1000万" in check_str:
                    grade_str = "2勝"
                elif "1勝" in check_str or "500万" in check_str:
                    grade_str = "1勝"
                elif "未勝利" in check_str or "新馬" in check_str:
                    grade_str = "未勝利"
                elif re.search(r'\bIcon_GradeType3\b', p_html) or re.search(r'(?<![A-Za-z0-9])(?:GIII|G3)(?![A-Za-z0-9])', check_str):
                    grade_str = "G3"
                elif re.search(r'\bIcon_GradeType2\b', p_html) or re.search(r'(?<![A-Za-z0-9])(?:GII|G2)(?![A-Za-z0-9])', check_str):
                    grade_str = "G2"
                elif re.search(r'\bIcon_GradeType1\b', p_html) or re.search(r'(?<![A-Za-z0-9])(?:GI|G1)(?![A-Za-z0-9])', check_str):
                    grade_str = "G1"
                elif re.search(r'\bIcon_GradeType(?:4|5)\b', p_html) or re.search(r'(?<![A-Za-z0-9])(?:L|OP)(?![A-Za-z0-9])', check_str):
                    grade_str = "OP"

                m_data05 = re.search(r'<div[^>]*class="[^"]*Data05[^"]*"[^>]*>(.*?)</div>', p_html, re.IGNORECASE | re.DOTALL)
                d5_text = re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', m_data05.group(1))).strip() if m_data05 else ""
                search_cd_text = d5_text if d5_text else p_text

                c_type, dist_val, time_str, cond_str = "芝", 1600, "-", "良"
                m_cd = re.search(r'(芝|ダ|障)\s*(\d{3,4})', search_cd_text)
                if not m_cd:
                    m_cd = re.search(r'(芝|ダ|障)\s*(\d{3,4})', p_text)
                if m_cd:
                    c_type = m_cd.group(1)
                    dist_val = int(m_cd.group(2))

                m_tm = re.search(r'(\d:\d{2}\.\d{1,2})', search_cd_text)
                if not m_tm:
                    m_tm = re.search(r'(\d:\d{2}\.\d{1,2})', p_text)
                if not m_tm and dist_val <= 1100:
                    m_tm = re.search(r'\b([5]\d\.\d{1,2})\b', search_cd_text)
                if m_tm:
                    cand_tm = m_tm.group(1)
                    if is_plausible_race_time(cand_tm, dist_val):
                        time_str = cand_tm

                m_cnd = re.search(r'\b(良|稍|重|不)\b', search_cd_text)
                if not m_cnd:
                    m_cnd = re.search(r'\b(良|稍|重|不)\b', p_text)
                if m_cnd:
                    cond_str = m_cnd.group(1)

                passing_str = "-"
                m_pass = re.search(r'(\d{1,2}(?:-\d{1,2})+)', p_text)
                if m_pass:
                    passing_str = m_pass.group(1)

                m_data06 = re.search(r'<div[^>]*class="[^"]*Data06[^"]*"[^>]*>(.*?)</div>', p_html, re.IGNORECASE | re.DOTALL)
                d6_html = m_data06.group(1) if m_data06 else ""
                d6_txt = re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', d6_html)).strip() if d6_html else ""

                m_data07 = re.search(r'<div[^>]*class="[^"]*Data07[^"]*"[^>]*>(.*?)</div>', p_html, re.IGNORECASE | re.DOTALL)
                d7_txt = re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', m_data07.group(1))).strip() if m_data07 else ""

                p_text_no_time = re.sub(r'\d:\d{2}\.\d{1,2}', ' ', p_text)

                up_val = "-"
                m_up = re.search(r'\(\s*(3[0-9]\.\d|4[0-5]\.\d)\s*\)', d6_txt or p_text_no_time)
                if m_up:
                    up_val = m_up.group(1)
                elif place_code != "99":
                    for m_cand in re.finditer(r'\b(3[1-9]\.\d|4[0-3]\.\d)\b', p_text_no_time):
                        up_val = m_cand.group(1)
                        break

                agari_rank = 99
                if place_code != "99" and d6_html:
                    if re.search(r'class="[^"]*(?:Rank_1|BgYellow)[^"]*"', d6_html, re.IGNORECASE):
                        agari_rank = 1
                    elif re.search(r'class="[^"]*(?:Rank_2|BgOrange)[^"]*"', d6_html, re.IGNORECASE):
                        agari_rank = 2
                    elif re.search(r'class="[^"]*(?:Rank_3|BgBlue)[^"]*"', d6_html, re.IGNORECASE):
                        agari_rank = 3

                margin_val = 0.0 if rank_val == 1.0 else None
                if margin_val is None and d7_txt:
                    m_mg = re.search(r'\(\s*([+-]?\d+\.\d+)\s*\)', d7_txt)
                    if m_mg:
                        raw_mg = float(m_mg.group(1))
                        if abs(raw_mg) <= 15.0:
                            margin_val = 0.0 if raw_mg < 0 else raw_mg

                w_val = None
                m_wt = re.search(r'(\d{3})\([+-]?\d+\)', d6_txt or p_text)
                if m_wt:
                    w_val = float(m_wt.group(1))

                kinryou_past = None
                m_d3 = re.search(r'<div[^>]*class="[^"]*Data03[^"]*"[^>]*>(.*?)</div>', p_html, re.IGNORECASE | re.DOTALL)
                m_d4 = re.search(r'<div[^>]*class="[^"]*Data04[^"]*"[^>]*>(.*?)</div>', p_html, re.IGNORECASE | re.DOTALL)
                d34_txt = " ".join([
                    re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', m.group(1))).strip()
                    for m in [m_d3, m_d4] if m
                ])
                if d34_txt:
                    m_kin_dec = re.search(r'(?<![\d.])(4[8-9]\.[05]|5[0-9]\.[05]|6[0-2]\.[05])(?![\d.])', d34_txt)
                    if m_kin_dec:
                        try:
                            cand_k = float(m_kin_dec.group(1))
                            if 48.0 <= cand_k <= 62.0:
                                kinryou_past = cand_k
                        except:
                            pass

                parsed_recent.append({
                    "date": date_str,
                    "course": f"{place_code}_{c_type}_{dist_val}",
                    "place_name": raw_place_name,
                    "race_name": race_title,
                    "grade": grade_str,
                    "rank": rank_val,
                    "time": time_str,
                    "up": up_val,
                    "agari_rank": agari_rank,
                    "passing": passing_str,
                    "cond": cond_str,
                    "margin": margin_val,
                    "weight": w_val,
                    "kinryou": kinryou_past
                })

            if parsed_recent:
                existing_list = runtime_enriched_db[bamei]
                for new_r in parsed_recent:
                    new_norm_date = normalize_date_str(new_r["date"])
                    matched = False
                    for ex_r in existing_list:
                        ex_norm_date = normalize_date_str(str(ex_r.get("date", "")))
                        same_date = (new_norm_date != "" and ex_norm_date == new_norm_date)
                        same_time = (new_r["time"] != "-" and str(ex_r.get("time", "")) == new_r["time"])
                        same_course = (new_r["course"] == str(ex_r.get("course", "")))
                        same_rank = (int(new_r["rank"]) == int(float(ex_r.get("rank", 99))))
                        if same_date or (same_time and same_course) or (same_course and same_rank and new_r["up"] != "-" and new_r["up"] == str(ex_r.get("up", ""))):
                            if new_norm_date: ex_r["date"] = new_norm_date
                            if new_r["course"]: ex_r["course"] = new_r["course"]
                            if new_r["place_name"]: ex_r["place_name"] = new_r["place_name"]
                            if new_r["time"] != "-": ex_r["time"] = new_r["time"]
                            if new_r["margin"] is not None: ex_r["margin"] = new_r["margin"]
                            ex_r["grade"] = new_r["grade"]
                            if new_r["race_name"]: ex_r["race_name"] = new_r["race_name"]
                            if new_r["passing"] != "-": ex_r["passing"] = new_r["passing"]
                            if new_r["up"] != "-": ex_r["up"] = new_r["up"]
                            elif new_r["course"].startswith("99_"): ex_r["up"] = "-"
                            if new_r["agari_rank"] <= 3: ex_r["agari_rank"] = new_r["agari_rank"]
                            if new_r["weight"] and not ex_r.get("weight"): ex_r["weight"] = new_r["weight"]
                            if new_r["kinryou"] and not ex_r.get("kinryou"): ex_r["kinryou"] = new_r["kinryou"]
                            matched = True
                            break
                    if not matched:
                        existing_list.append(new_r)

                runtime_enriched_db[bamei] = sort_records_chronologically(existing_list)
                enriched_horse_count += 1

        return enriched_horse_count > 0, enriched_horse_count
    except Exception:
        return False, 0


def evaluate_pedigree_and_distance_aptitude(
    bamei: str, course_type: str, target_distance: int, track_cond: str, cushion_val: float, expected_pace: str = "M_JIRIKI"
) -> tuple[float, float, str, List[str]]:
    ped = get_horse_pedigree_info(bamei)
    sire = ped.get("sire", "")
    bms = ped.get("bms", "")

    default_prof = {"stamina": 1.0, "heavy": 1.0, "lonspa": 1.0, "dirt_wet": 1.5}
    sire_prof = SIRE_APTITUDE_DB.get(sire, default_prof)
    bms_prof = SIRE_APTITUDE_DB.get(bms, default_prof)

    stamina_index = (sire_prof["stamina"] * 0.75) + (bms_prof["stamina"] * 0.25) if bms else sire_prof["stamina"]
    heavy_index = (sire_prof["heavy"] * 0.70) + (bms_prof["heavy"] * 0.30) if bms else sire_prof["heavy"]
    lonspa_index = (sire_prof["lonspa"] * 0.75) + (bms_prof["lonspa"] * 0.25) if bms else sire_prof["lonspa"]
    dirt_wet_index = (sire_prof.get("dirt_wet", 1.5) * 0.75) + (bms_prof.get("dirt_wet", 1.5) * 0.25) if bms else sire_prof.get("dirt_wet", 1.5)

    records = get_active_horse_records(bamei)
    max_good_dist = 0
    proven_heavy_turf_runs = 0
    proven_heavy_turf_bad_runs = 0
    proven_heavy_dirt_runs = 0
    proven_heavy_dirt_bad_runs = 0

    for r in records:
        try:
            rk = float(r.get('rank', 99))
            mg = infer_margin_seconds(r)
            cf = infer_class_factor(r)
            c_str = str(r.get('course', ''))
            m_d = re.search(r'(\d{3,4})', c_str)
            d_val = int(m_d.group(1)) if m_d else 0
            cnd = str(r.get('cond', '良'))

            is_good = (rk <= 3.0) or (mg <= 0.35) or (cf >= 1.12 and rk <= 5.0 and mg <= 0.45)
            is_clear_bad = (rk >= 6.0 and mg >= 0.60 and cf <= 1.12)

            if is_good and d_val > max_good_dist:
                max_good_dist = d_val

            if cnd in ['稍', '重', '不']:
                if 'ダ' in c_str:
                    if is_good:
                        proven_heavy_dirt_runs += 1
                    elif is_clear_bad:
                        proven_heavy_dirt_bad_runs += 1
                else:
                    if is_good:
                        proven_heavy_turf_runs += 1
                    elif is_clear_bad:
                        proven_heavy_turf_bad_runs += 1
        except:
            continue

    dist_mult = 1.00
    notes = []

    if target_distance >= 2200:
        has_2200_proof = (max_good_dist >= 2200) or (len(records) <= 2)
        if stamina_index >= 2.5:
            if has_2200_proof:
                dist_mult *= 1.028 if target_distance >= 2500 else 1.020
                notes.append("中長距離血統◎")
            else:
                dist_mult *= 1.008
                notes.append("血統長め可も2200m+課題")
        elif stamina_index >= 2.0:
            dist_mult *= 1.012 if has_2200_proof else 1.004
            notes.append("距離血統○")
        elif stamina_index <= -0.5:
            dist_mult *= 0.955

    elif target_distance <= 1400:
        if stamina_index <= -1.0:
            dist_mult *= 1.02
        elif stamina_index >= 2.8:
            dist_mult *= 0.97

    range_mult, dist_badges, _ = evaluate_distance_range_and_shift(
        bamei, target_distance, stamina_index, expected_pace
    )
    dist_mult *= range_mult

    heavy_mult = 1.00
    if course_type == "ダ" and track_cond in ["稍", "重", "不"]:
        if proven_heavy_dirt_runs == 0 and proven_heavy_dirt_bad_runs >= 2:
            heavy_mult = 0.960
            dist_badges.append(f"⚠️湿ダート実績劣勢(0/{proven_heavy_dirt_bad_runs}好走)")
            notes.append("湿ダート実績劣勢")
        elif dirt_wet_index >= 2.5:
            heavy_mult *= 1.028
            notes.append("🌊湿ダート血統◎")

    elif course_type == "芝" and (track_cond in ["稍", "重", "不"] or cushion_val <= 8.9):
        if proven_heavy_turf_runs == 0 and proven_heavy_turf_bad_runs >= 2:
            heavy_mult = 0.955 if track_cond in ["重", "不"] else 0.968
            dist_badges.append(f"⚠️道悪実績劣勢(0/{proven_heavy_turf_bad_runs}好走・ノメり注意)")
            notes.append("道悪実績劣勢")
        elif proven_heavy_turf_runs >= 1 and heavy_index <= 0.8:
            heavy_mult = 1.010
            notes.append("☔血統克服・道悪対応○")
        else:
            if heavy_index >= 2.5:
                heavy_mult *= 1.032 if track_cond in ["重", "不"] else 1.022
                notes.append("☔芝道悪血統◎")
            elif heavy_index >= 2.0:
                heavy_mult *= 1.018 if track_cond in ["重", "不"] else 1.012
                notes.append("☔芝道悪血統○")
            elif heavy_index <= 0.7 and track_cond in ["重", "不"]:
                heavy_mult *= 0.962

    lonspa_mult = 1.012 if (target_distance >= 2000 and lonspa_index >= 1.9) else 1.00

    stage1_ped_mult = float(np.clip(dist_mult, 0.92, 1.06))
    stage2_ped_mult = float(np.clip(dist_mult * heavy_mult * lonspa_mult, 0.90, 1.10))

    ped_label = ""
    if sire:
        bms_str = f"×母父{bms}" if bms else ""
        note_str = f"({','.join(notes[:2])})" if notes else ""
        ped_label = f"🧬父{sire}{bms_str}{note_str}"
    elif notes:
        ped_label = f"🧬{','.join(notes[:2])}"

    return stage1_ped_mult, stage2_ped_mult, ped_label, dist_badges


def evaluate_rotation_aptitude(
    bamei: str, target_race_date: Optional[datetime], power_score: float, target_distance: int
) -> tuple[float, str]:
    records = get_active_horse_records(bamei)
    if not records:
        return 1.00, "初出走/履歴なし"

    proven_graded_performer = False
    for r in records:
        try:
            cf = infer_class_factor(r)
            rk = float(r.get("rank", 99))
            mg = infer_margin_seconds(r)
            if cf >= 1.12 and (rk <= 3.0 or mg <= 0.35):
                proven_graded_performer = True
                break
        except:
            continue

    dated_recs = []
    for r in records:
        dt = parse_date_str(r.get("date", ""))
        if dt is not None:
            dated_recs.append((dt, r))

    if not dated_recs:
        return 1.00, "ローテ標準"

    dated_recs.sort(key=lambda x: x[0])
    last_dt, last_rec = dated_recs[-1]

    if target_race_date is None or target_race_date <= last_dt:
        if len(dated_recs) >= 2:
            prev_dt, _ = dated_recs[-2]
            gap_days = (last_dt - prev_dt).days
            if 60 <= gap_days <= 140:
                return (1.032 if power_score >= 0.74 else 1.022), "🔄叩き2走目(上昇◎)"
            elif gap_days >= 145 and proven_graded_performer:
                return 1.012, "🛡️G1/重賞実績・直行仕上げ○"
        return 1.00, "順調"

    days_since_last = (target_race_date - last_dt).days
    weeks_approx = max(1, round(days_since_last / 7.0)) - 1
    gap_before_last = (last_dt - dated_recs[-2][0]).days if len(dated_recs) >= 2 else 0
    gap_before_prev2 = (dated_recs[-2][0] - dated_recs[-3][0]).days if len(dated_recs) >= 3 else 0
    last_cf = infer_class_factor(last_rec)

    if gap_before_last >= 60 and 18 <= days_since_last <= 52:
        if power_score >= 0.75 or last_cf >= 1.04:
            return 1.035, f"🔄叩き2走目・中{weeks_approx}週(本番上昇◎)"
        return 1.022, f"🔄叩き2走目・中{weeks_approx}週(上積み○)"

    if gap_before_prev2 >= 60 and 18 <= gap_before_last <= 48 and 18 <= days_since_last <= 52:
        return 1.018, f"🔄叩き3走目・中{weeks_approx}週(充実期○)"

    if days_since_last >= 150:
        if proven_graded_performer or power_score >= 0.80:
            return 1.010, f"🛡️実績馬・直行仕上げ○({days_since_last}日ぶり)"
        return 0.968, f"休養明け({days_since_last}日ぶり)"

    if 70 <= days_since_last < 150:
        if proven_graded_performer or power_score >= 0.77:
            return 1.012, f"🛡️実績馬・フレッシュ好ローテ(中{weeks_approx}週)"
        return 0.988, f"休み明け・中{weeks_approx}週"

    if days_since_last <= 14:
        return (0.970 if target_distance >= 2200 else 0.990), f"間隔詰まり(中{max(0, weeks_approx)}週)"

    if 21 <= days_since_last <= 52:
        return 1.010, f"好ローテ(中{weeks_approx}週)"

    return 1.000, f"中{weeks_approx}週"


def calc_jra_wakuban(umaban: int, total_horses: int) -> int:
    if total_horses <= 8:
        return max(1, min(8, umaban))
    double_frames = min(8, total_horses - 8)
    triple_frames = max(0, total_horses - 16)
    single_frames = 8 - double_frames
    if umaban <= single_frames:
        return umaban
    rem = umaban - single_frames
    normal_double_count = double_frames - triple_frames
    if rem <= normal_double_count * 2:
        return single_frames + math.ceil(rem / 2.0)
    rem2 = rem - (normal_double_count * 2)
    return single_frames + normal_double_count + math.ceil(rem2 / 3.0)


def get_pci_label(pci_val):
    if pci_val < 48.0: return "A"
    elif pci_val <= 52.0: return "B"
    else: return "C"


def get_horse_pci_stats(bamei_str):
    records = get_active_horse_records(bamei_str)[-8:]
    if not records: return 50.0, "B"
    good_pcis = []
    all_pcis = []
    for r in records:
        pci = calc_single_pci(r.get('course', ''), r.get('time', ''), r.get('up', ''))
        if pci is not None:
            all_pcis.append(pci)
            try:
                if 1.0 <= float(r.get('rank', 99)) <= 3.0:
                    good_pcis.append(pci)
            except:
                pass
    target_pcis = good_pcis if good_pcis else all_pcis
    if not target_pcis: return 50.0, "B"
    avg_pci = round(float(np.mean(target_pcis)), 1)
    return avg_pci, get_pci_label(avg_pci)


def get_horse_real_stats(bamei_str) -> tuple[float, Optional[float], int, float, bool]:
    records = get_active_horse_records(bamei_str)
    if not records: return 8.0, None, 0, 0.5, False

    shussou_kaisuu = len(records)
    try:
        raw_zenso = float(records[-1].get('rank', 8.0))
    except:
        raw_zenso = 8.0

    up_list = []
    for r in records[-3:]:
        try:
            c_str_u = str(r.get('course', ''))
            if c_str_u.startswith("99_"):
                continue
            u = float(r.get('up', 0))
            rk_u = float(r.get('rank', 99))
            mg_u = infer_margin_seconds(r)
            cf_u = infer_class_factor(r)

            if '芝' in c_str_u and u >= 39.0 and rk_u >= 6.0:
                continue
            if 30.0 <= u <= 45.0:
                if '芝' in c_str_u and u >= 35.8 and cf_u >= 1.04 and (rk_u <= 5.0 or mg_u <= 0.50):
                    u = 35.3
                up_list.append(u)
        except:
            pass
    avg_agari: Optional[float] = round(float(np.mean(up_list)), 2) if up_list else None

    makuri_flag = False
    recent_scores = []
    career_scores = []
    g1_win_floor = 0.0
    g1_place_floor = 0.0
    agari_rank_bonus = 0.0

    scan_records = records[-8:]
    recent_start_idx = max(0, len(scan_records) - 5)

    for idx, r in enumerate(scan_records):
        is_recent_5 = (idx >= recent_start_idx)
        passing = str(r.get('passing', ''))
        if '-' in passing and is_recent_5:
            try:
                p_nums = [int(x) for x in passing.split('-') if x.isdigit()]
                if len(p_nums) >= 2 and (p_nums[0] - p_nums[-1]) >= 3:
                    makuri_flag = True
            except:
                pass

        cf = infer_class_factor(r)
        margin = infer_margin_seconds(r)
        try:
            rk = float(r.get('rank', 99))
        except:
            rk = 99.0

        course_str = str(r.get('course', ''))
        date_str = normalize_date_str(str(r.get('date', '')))
        lvl_bonus = RECENT_RACE_LEVEL_MAP.get((date_str, course_str), 0.0)

        m_dist = re.search(r'(\d{3,4})', course_str)
        dist = float(m_dist.group(1)) if m_dist else 2000.0

        capped_margin = min(max(margin, 0.0), 2.0)
        adjusted_margin = capped_margin * (2000.0 / dist) if dist > 0 else capped_margin
        run_score = float(np.clip((cf + lvl_bonus) - (adjusted_margin * 0.14), 0.10, 1.24))

        if cf <= 0.68:
            run_score = min(run_score, 0.72)
        elif cf <= 0.78:
            run_score = min(run_score, 0.80)

        if cf >= 1.20:
            if rk <= 1.0 or margin <= 0.05:
                g1_win_floor = max(g1_win_floor, 0.86)
            elif rk <= 3.0 or margin <= 0.25:
                g1_place_floor = max(g1_place_floor, 0.82)
            elif rk <= 5.0 or margin <= 0.45:
                g1_place_floor = max(g1_place_floor, 0.79)
        elif cf >= 1.10:
            if rk <= 1.0 or margin <= 0.10:
                g1_place_floor = max(g1_place_floor, 0.80)
            elif rk <= 3.0 or margin <= 0.30:
                g1_place_floor = max(g1_place_floor, 0.76)

        is_good_finish = (rk <= 5.0 and margin <= 0.55) or (rk <= 3.0)
        ag_rk = int(r.get('agari_rank', 99))
        single_pci = calc_single_pci(course_str, r.get('time', ''), r.get('up', ''))
        if is_good_finish:
            if ag_rk == 1:
                agari_rank_bonus += 0.016 * (1.2 if cf >= 1.00 else 0.7)
            elif ag_rk in [2, 3]:
                agari_rank_bonus += 0.009 * (1.1 if cf >= 1.00 else 0.6)
            elif single_pci is not None and single_pci >= 53.5 and rk <= 4.0 and cf >= 1.00:
                agari_rank_bonus += 0.014

        career_scores.append(run_score)
        if is_recent_5:
            recent_scores.append(run_score)

    agari_rank_bonus = min(agari_rank_bonus, 0.048)

    if recent_scores:
        weights = np.linspace(1.0, 2.5, len(recent_scores))
        recent_weighted = float(np.average(recent_scores, weights=weights))
        sorted_career = sorted(career_scores, reverse=True)
        top2_peak = float(np.mean(sorted_career[:2])) if len(sorted_career) >= 2 else sorted_career[0]
        base_power = (recent_weighted * 0.72) + (top2_peak * 0.28)

        if g1_win_floor > base_power:
            base_power = (base_power * 0.55) + (g1_win_floor * 0.45)
        elif g1_place_floor > base_power:
            base_power = (base_power * 0.68) + (g1_place_floor * 0.32)

        power_score = float(np.clip(base_power + agari_rank_bonus, 0.15, 1.25))
    else:
        power_score = 0.50

    return raw_zenso, avg_agari, shussou_kaisuu, power_score, makuri_flag


def get_course_rpci_stats(course_key):
    c_stats = course_history_db.get(course_key, {})
    pace_f = c_stats.get('pace_first', [])
    pace_l = c_stats.get('pace_last', [])
    avg_pace_f = float(np.mean(pace_f)) if pace_f else 35.0
    avg_pace_l = float(np.mean(pace_l)) if pace_l else 35.0
    rpci = round((avg_pace_f / avg_pace_l) * 50.0, 1) if avg_pace_l > 0 else 50.0
    rpci_type = get_pci_label(rpci)

    if rpci < 48.0: rec_pace = "H_MAEKUZURE"
    elif rpci < 49.8: rec_pace = "M_LONSPA"
    elif rpci <= 52.0: rec_pace = "M_JIRIKI"
    elif rpci <= 53.2: rec_pace = "S_LONSPA"
    else: rec_pace = "S_YOIDON"
    return rpci, rpci_type, rec_pace


def adjust_pace_times(expected_pace, avg_pace_f, avg_pace_l, avg_req_up):
    if expected_pace in ["S_YOIDON", "S"]: return avg_pace_f + 1.4, avg_pace_l - 1.4, avg_req_up - 1.0
    elif expected_pace == "S_LONSPA": return avg_pace_f + 0.8, avg_pace_l - 0.8, avg_req_up - 0.4
    elif expected_pace == "M_LONSPA": return avg_pace_f - 0.4, avg_pace_l + 0.4, avg_req_up + 0.3
    elif expected_pace in ["H_MAEKUZURE", "H"]: return avg_pace_f - 1.4, avg_pace_l + 1.4, avg_req_up + 1.0
    else: return avg_pace_f, avg_pace_l, avg_req_up


def parse_finished_race_html_odds(
    result_html: str, bamei_to_umaban: Optional[Dict[str, int]] = None
) -> tuple[Dict[int, float], Dict[int, tuple[float, float]]]:
    odds_map: Dict[int, float] = {}
    weight_map: Dict[int, tuple[float, float]] = {}

    if not result_html or "HorseList" not in result_html:
        return odds_map, weight_map
    if "Result_Num" not in result_html and "Pay_Table" not in result_html and "All_Result_Table" not in result_html:
        return odds_map, weight_map

    rows = re.findall(r'<tr[^>]*class="[^"]*HorseList[^"]*"[^>]*>(.*?)</tr>', result_html, re.DOTALL | re.IGNORECASE)
    for row in rows:
        try:
            tds = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
            if len(tds) < 8:
                continue

            umaban = 0
            if bamei_to_umaban:
                b_m = re.search(r'<span[^>]*class="[^"]*Horse_Name[^"]*"[^>]*>(.*?)</span>', row, re.IGNORECASE | re.DOTALL)
                if not b_m:
                    b_m = re.search(r'<a[^>]*href="[^"]*horse/\d+[^"]*"[^>]*>(.*?)</a>', row, re.IGNORECASE | re.DOTALL)
                if b_m:
                    b_clean = re.sub(r'<[^>]*>', '', b_m.group(1)).strip()
                    if b_clean in bamei_to_umaban:
                        umaban = bamei_to_umaban[b_clean]

            if umaban == 0 and len(tds) >= 3:
                cand_umaban = re.sub(r'<[^>]*>', '', tds[2]).strip()
                if cand_umaban.isdigit():
                    u_val = int(cand_umaban)
                    if 1 <= u_val <= 18:
                        umaban = u_val
            if umaban == 0:
                continue

            odds_val = None
            o_m = re.search(r'<td[^>]*class="[^"]*Odds\s+Txt_R[^"]*"[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
            if o_m:
                o_txt = re.sub(r'<[^>]*>', '', o_m.group(1)).strip().replace(',', '')
                m_fl = re.search(r'(\d+\.\d+)', o_txt)
                if m_fl:
                    odds_val = float(m_fl.group(1))

            if odds_val is None:
                odds_cells = re.findall(r'<td[^>]*class="[^"]*Odds[^"]*"[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
                for cell in odds_cells:
                    c_txt = re.sub(r'<[^>]*>', '', cell).strip().replace(',', '')
                    m_fl = re.search(r'^(\d+\.\d+)$', c_txt)
                    if m_fl:
                        odds_val = float(m_fl.group(1))
                        break

            if odds_val is None and len(tds) >= 11:
                for idx_td in [10, 9]:
                    if idx_td < len(tds):
                        c_txt = re.sub(r'<[^>]*>', '', tds[idx_td]).strip().replace(',', '')
                        if re.match(r'^\d+\.\d+$', c_txt):
                            val_f = float(c_txt)
                            if 1.0 <= val_f <= 9999.9:
                                odds_val = val_f
                                break

            if odds_val is not None and odds_val >= 1.0:
                odds_map[umaban] = odds_val

            w_m = re.search(r'<td[^>]*class="[^"]*Weight[^"]*"[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
            if w_m:
                w_str = re.sub(r'<[^>]*>', '', w_m.group(1)).strip()
                m_weight = re.search(r'(\d{3})\s*\(([+-]?\d+)\)', w_str)
                if m_weight:
                    weight_map[umaban] = (float(m_weight.group(1)), float(m_weight.group(2)))
        except:
            continue

    return odds_map, weight_map


def fetch_future_race_js_odds(race_id: str, headers: dict) -> tuple[Dict[int, float], str]:
    odds_map: Dict[int, float] = {}
    js_headers = {
        'User-Agent': headers.get('User-Agent', _NK_USER_AGENTS[0]),
        'Referer': f'https://race.netkeiba.com/race/shutuba.html?race_id={race_id}',
        'X-Requested-With': 'XMLHttpRequest',
        'Accept': 'application/json, text/javascript, */*; q=0.01'
    }

    raw_url = f"https://race.netkeiba.com/api/api_get_jra_odds.html?pid=api_get_jra_odds&race_id={race_id}&type=1&action=init&sort=odds&compress=0&output=json"
    url = _build_nk_request_url(raw_url)
    api_status_str = ""
    try:
        time.sleep(0.25)
        resp = http_session.get(url, headers=js_headers, timeout=4.5)
        if resp.status_code == 200:
            payload = resp.json()
            if isinstance(payload, dict):
                status_val = str(payload.get("status", "")).lower()
                data_obj = payload.get("data")
                if isinstance(data_obj, dict):
                    odds_root = data_obj.get("odds")
                    if isinstance(odds_root, dict):
                        tan_dict = odds_root.get("1")
                        if isinstance(tan_dict, dict):
                            temp_map: Dict[int, float] = {}
                            for k_umaban, v_arr in tan_dict.items():
                                try:
                                    u_num = int(str(k_umaban).strip())
                                    raw_o = v_arr[0] if isinstance(v_arr, (list, tuple)) and len(v_arr) > 0 else v_arr
                                    o_str = str(raw_o).strip().replace(',', '')
                                    if o_str and o_str not in ['---.-', '--.-', '-', '']:
                                        o_val = float(o_str)
                                        if 1.0 <= o_val <= 9999.9:
                                            temp_map[u_num] = o_val
                                except:
                                    continue
                            if len(temp_map) >= 2:
                                odds_map = temp_map
                                api_status_str = status_val
    except:
        pass

    if len(odds_map) >= 2:
        return odds_map, ("js_yoso" if api_status_str == "yoso" else "js_realtime")
    return {}, "none"


def fetch_hybrid_odds_and_result_weights(
    race_id: str, shutuba_html: str, headers: dict, bamei_to_umaban: Optional[Dict[str, int]] = None
) -> tuple[Dict[int, float], Dict[int, tuple[float, float]], str, str]:
    # 1. まず出馬表HTML内に埋め込まれているオッズを確認（追加通信ゼロ）
    inline_odds: Dict[int, float] = {}
    for m_in in re.finditer(r'id="odds-1_0*(\d+)"[^>]*>\s*(\d+\.\d+)\s*<', shutuba_html):
        try:
            inline_odds[int(m_in.group(1))] = float(m_in.group(2))
        except:
            pass

    # 2. 終了レース（result.html）チェック（WAF規制中は自動スキップ）
    if not is_nk_waf_throttled():
        res_html = cached_get_html(
            f"https://race.netkeiba.com/race/result.html?race_id={race_id}",
            headers, timeout=3.5
        )
        if res_html:
            html_odds, html_weights = parse_finished_race_html_odds(res_html, bamei_to_umaban)
            if len(html_odds) >= 2:
                return (
                    html_odds,
                    html_weights,
                    "html_result",
                    f"✅ オッズ自動取得 [終了レース・HTML形式]: レース結果HTMLから確定単勝オッズ（{len(html_odds)}頭）を反映しました。"
                )

    # 3. 未来・当日レースはJS APIから取得（WAFに引っかかりにくい）
    js_odds, js_mode = fetch_future_race_js_odds(race_id, headers)
    if len(js_odds) >= 2:
        if js_mode == "js_yoso":
            return (
                js_odds,
                {},
                "js_yoso",
                f"ℹ️ オッズ自動取得 [未来レース・予想オッズ]: JS APIから予想オッズ（{len(js_odds)}頭）を反映しました。"
            )
        return (
            js_odds,
            {},
            "js_realtime",
            f"✅ オッズ自動取得 [最新オッズ]: JS APIから単勝オッズ（{len(js_odds)}頭）を反映しました。"
        )

    if len(inline_odds) >= 2:
        return (
            inline_odds,
            {},
            "html_inline",
            f"✅ オッズ自動取得 [出馬表HTML]: 単勝オッズ（{len(inline_odds)}頭）を反映しました。"
        )

    return (
        {},
        {},
        "manual_required",
        "⚠️ オッズ未発売のため初期値(10.0倍)をセットしました。必要に応じて手動で入力してください。"
    )


def infer_auto_condition_override(
    bamei: str, weight_val: float, change_val: float, weight_announced: bool,
    zenso: float, power_score: float, kaisuu: int
) -> tuple[str, str]:
    if not weight_announced:
        return "1.00", "馬体重未発表（手動設定可）"

    records = get_active_horse_records(bamei)
    good_weights = []
    for r in records:
        try:
            rk = float(r.get('rank', 99))
            w = float(r.get('weight', r.get('bataijuu', 0)))
            if 1.0 <= rk <= 3.0 and 350.0 <= w <= 620.0:
                good_weights.append(w)
        except:
            pass
    best_weight = float(np.mean(good_weights)) if good_weights else None

    if change_val <= -14.0 or (change_val <= -10.0 and weight_val < 440.0):
        return "0.88", f"極端な馬体減({int(change_val)}kg)・深刻な輸送細化"
    if -12.0 <= change_val <= -10.0:
        if weight_val >= 500.0 and power_score >= 0.65:
            return "1.00", f"大型馬の絞り込み({int(change_val)}kg)・許容範囲"
        return "0.94", f"馬体減({int(change_val)}kg)・やや細化注意"
    if -8.0 <= change_val <= -4.0:
        if best_weight and abs(weight_val - best_weight) <= 3.0:
            return "1.03", f"ベスト体重へ引き締め({int(change_val)}kg)・好仕上がり"
        if weight_val >= 480.0:
            return "1.00", f"大型馬の引き締め({int(change_val)}kg)・標準範囲"
        if change_val == -8.0 and weight_val < 460.0:
            return "0.97", f"やや馬体減({int(change_val)}kg)・微減点のみ"
        return "1.00", f"本番仕様の引き締め({int(change_val)}kg)・標準"
    if -2.0 <= change_val <= 2.0:
        if power_score >= 0.72 and zenso <= 3.0 and kaisuu >= 2:
            return "1.04", f"好調維持({change_val:+.0f}kg)・好仕上がり"
        return "1.00", "馬体安定（標準）"
    if 4.0 <= change_val <= 10.0:
        if best_weight and abs(weight_val - best_weight) <= 3.0:
            return "1.03", f"ベスト体重合致({change_val:+.0f}kg)・充実"
        if zenso <= 4.0 or power_score >= 0.65:
            return "1.03", f"好走圏内の馬体増({change_val:+.0f}kg)・成長分"
        if change_val >= 8.0 and zenso >= 8.0 and power_score < 0.52:
            return "0.95", f"凡走後の馬体増({change_val:+.0f}kg)・やや太め注意"
        return "1.00", "標準範囲内"
    if change_val >= 12.0:
        if power_score >= 0.68 and zenso <= 3.0:
            return "1.02", f"実績馬の馬体増({change_val:+.0f}kg)・成長分"
        return "0.94", f"大幅馬体増({change_val:+.0f}kg)・太め残り注意"
    return "1.00", "標準"


def auto_detect_expected_pace(
    horses_data: list, course_rpci: float, track_condition: str = "良", course_type: str = "芝"
) -> tuple[str, str, str]:
    if not horses_data or len(horses_data) < 2:
        return "M_JIRIKI", "manual_required", "⚠️ 出走馬データが不足しているため標準ペース（ミドル①）にセットしました。"

    total_h = len(horses_data)
    nige_cnt = sum(1 for h in horses_data if int(round(h.get("kyakushitsu", 2))) == 1)
    senkou_cnt = sum(1 for h in horses_data if int(round(h.get("kyakushitsu", 2))) == 2)
    makuri_cnt = sum(1 for h in horses_data if h.get("makuri_flag", False))
    fast_early_cnt = sum(1 for h in horses_data if h.get("early_3f_sec", 35.8) <= 34.8)
    front_ratio = (nige_cnt + senkou_cnt) / float(total_h)
    avg_pci = float(np.mean([h.get("pci", 50.0) for h in horses_data]))

    valid_odds_h = [h for h in horses_data if h.get("odds", 0) > 1.0]
    fav5 = sorted(valid_odds_h, key=lambda x: x["odds"])[:5] if len(valid_odds_h) >= 5 else horses_data[:5]
    fav5_closers = sum(1 for h in fav5 if int(round(h.get("kyakushitsu", 2))) >= 3)

    if course_type == "ダ" and track_condition in ["稍", "重", "不"]:
        pace = "M_JIRIKI" if nige_cnt <= 2 else "H_MAEKUZURE"
        msg = f"✅ 展開自動判定: ダート{track_condition}馬場（脚抜き高速・前止まらない傾向）➔ 『{pace}（先行スピード重視）』を自動セット"
    elif nige_cnt >= 3 or (nige_cnt >= 2 and (front_ratio >= 0.48 or fast_early_cnt >= 3)) or (course_rpci < 48.0 and nige_cnt >= 2):
        pace = "H_MAEKUZURE"
        msg = f"✅ 展開自動判定: 逃げ{nige_cnt}頭・先行{senkou_cnt}頭（テン速馬{fast_early_cnt}頭）で先行激化 ➔ 『ハイ① 前崩れ消耗戦』を自動セット"
    elif course_type == "芝" and track_condition in ["重", "不"] and nige_cnt >= 1:
        pace = "M_LONSPA"
        msg = f"✅ 展開自動判定: 芝・道悪（{track_condition}馬場）×先行争い ➔ 上がりがかかる『ミドル② タフ持続ロンスパ戦』を自動セット"
    elif fav5_closers >= 4 and nige_cnt <= 1:
        pace = "S_LONSPA" if makuri_cnt >= 1 else "S_YOIDON"
        msg = f"✅ 展開自動判定: 上位人気5頭中{fav5_closers}頭が差し・追込で後方牽制濃厚（前の伏兵残り警戒！）➔ 『{pace}』を自動セット"
    elif (nige_cnt >= 2 and makuri_cnt >= 2) or (front_ratio >= 0.36 and avg_pci < 50.3) or (48.0 <= course_rpci < 49.8 and nige_cnt >= 1):
        pace = "M_LONSPA"
        msg = f"✅ 展開自動判定: 逃げ{nige_cnt}頭・先行{senkou_cnt}頭 / マクリ実績{makuri_cnt}頭 ➔ 『ミドル② タフ持続ロンスパ戦』を自動セット"
    elif (nige_cnt == 0 and front_ratio <= 0.25 and avg_pci >= 51.8) or (nige_cnt <= 1 and course_rpci > 53.0 and makuri_cnt == 0):
        pace = "S_YOIDON"
        msg = f"✅ 展開自動判定: 逃げ{nige_cnt}頭・先行{senkou_cnt}頭と手薄＆平均PCI {avg_pci:.1f} ➔ 『スロー① 直線ヨーイドン』を自動セット"
    elif nige_cnt <= 1 and front_ratio <= 0.35 and (makuri_cnt >= 1 or 51.5 <= course_rpci <= 53.2):
        pace = "S_LONSPA"
        msg = f"✅ 展開自動判定: 逃げ{nige_cnt}頭で道中緩むがマクリ・持続力馬あり ➔ 『スロー② ロンスパ・マクリ戦』を自動セット"
    else:
        pace = "M_JIRIKI"
        msg = f"✅ 展開自動判定: 逃げ{nige_cnt}頭・先行{senkou_cnt}頭（先行勢{int(front_ratio*100)}%）の標準隊列 ➔ 『ミドル① 地力・総合力勝負』を自動セット"

    return pace, "auto_detected", msg


def parse_single_race_result_for_bias(res_html: str, target_track_type: str) -> Optional[List[Dict[str, int]]]:
    if not res_html or "HorseList" not in res_html:
        return None
    if "Result_Num" not in res_html and "PassageRate" not in res_html and "All_Result_Table" not in res_html:
        return None

    m_tr = re.search(r'(芝|ダ|障害)(?:専門)?(\d{3,4})m', res_html)
    if not m_tr:
        return None
    r_type = "障" if m_tr.group(1) == "障害" else m_tr.group(1)
    if r_type != target_track_type:
        return []

    rows = re.findall(r'<tr[^>]*class="[^"]*HorseList[^"]*"[^>]*>(.*?)</tr>', res_html, re.DOTALL | re.IGNORECASE)
    if len(rows) < 3:
        return None

    total_h = len(rows)
    top3_info = []
    for row in rows[:3]:
        waku = 0
        w_m = re.search(r'<td[^>]*class="[^"]*Waku[^"]*"[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
        if w_m:
            w_s = re.sub(r'<[^>]*>', '', w_m.group(1)).strip()
            if w_s.isdigit(): waku = int(w_s)
        if waku == 0:
            tds = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
            if len(tds) >= 3:
                u_s = re.sub(r'<[^>]*>', '', tds[2]).strip()
                if u_s.isdigit(): waku = calc_jra_wakuban(int(u_s), total_h)

        last_corner = 0
        p_m = re.search(r'<td[^>]*class="[^"]*PassageRate[^"]*"[^>]*>(.*?)</td>', row, re.IGNORECASE | re.DOTALL)
        if p_m:
            p_s = re.sub(r'<[^>]*>', '', p_m.group(1)).strip()
            nums = [int(x) for x in p_s.split('-') if x.strip().isdigit()]
            if nums: last_corner = nums[-1]
        if last_corner == 0:
            p_m2 = re.search(r'>\s*(\d{1,2}(?:-\d{1,2})+)\s*<', row)
            if p_m2:
                nums = [int(x) for x in p_m2.group(1).split('-') if x.strip().isdigit()]
                if nums: last_corner = nums[-1]

        if waku > 0:
            top3_info.append({"waku": waku, "last_corner": last_corner})

    return top3_info if top3_info else None


def detect_target_race_weekday(shutuba_html: str, day_num: int) -> Optional[int]:
    dt = extract_target_race_date(shutuba_html)
    if dt is not None:
        return dt.weekday()
    act_m = re.search(r'<dd[^>]*class="[^"]*Active[^"]*"[^>]*>(.*?)</dd>', shutuba_html, re.IGNORECASE | re.DOTALL)
    if act_m:
        act_txt = act_m.group(1)
        if "土" in act_txt: return 5
        if "日" in act_txt: return 6
        if "月" in act_txt: return 0
    if day_num == 1:
        return 5
    return None


def auto_detect_track_bias(
    race_id: str, target_track_type: str, shutuba_html: str, rail_code: str = "", rail_msg: str = "",
    track_cond: str = "良", start_ts: float = 0.0
) -> tuple[str, str, str, str]:
    """
    規制対策スリム化版：最大3レースまでの参照に制限し、WAF規制検知時は即スキップ。
    """
    try:
        if len(race_id) < 12 or not race_id.isdigit():
            return "フラット", "中", "manual_required", "⚠️ トラックバイアスは手動で設定してください。"

        prefix_8 = race_id[:8]
        day_num = int(race_id[8:10])
        race_num = int(race_id[10:12])
        rail_suffix = f" （{rail_msg}）" if rail_msg else ""

        if is_nk_waf_throttled() or (start_ts > 0.0 and (time.time() - start_ts) > 12.5):
            return "フラット", "中", "manual_required", f"ℹ️ 規制回避・高速レスポンス優先のためバイアス手動設定モードにしました。{rail_suffix}"

        weekday = detect_target_race_weekday(shutuba_html, day_num)
        is_saturday_race = (weekday == 5) or (day_num == 1)

        headers = {'User-Agent': _NK_USER_AGENTS[0]}
        collected_top3 = []
        sampled_same_day = 0
        sampled_prev_day = 0

        if race_num >= 2:
            checked_cnt = 0
            for r_no in range(race_num - 1, 0, -1):
                if sampled_same_day >= 2 or checked_cnt >= 3 or is_nk_waf_throttled():
                    break
                if start_ts > 0.0 and (time.time() - start_ts) > 13.5:
                    break
                checked_cnt += 1
                cid = f"{prefix_8}{day_num:02d}{r_no:02d}"
                r_html = cached_get_html(f"https://race.netkeiba.com/race/result.html?race_id={cid}", headers, timeout=2.5)
                if r_html is None:
                    break
                parsed = parse_single_race_result_for_bias(r_html, target_track_type)
                if parsed is None and r_no == race_num - 1:
                    break
                if parsed:
                    collected_top3.extend(parsed)
                    sampled_same_day += 1

        if sampled_same_day == 0 and day_num >= 2 and not is_saturday_race and not is_nk_waf_throttled():
            prev_day = day_num - 1
            for r_no in [11, 10, 9]:
                if sampled_prev_day >= 2 or is_nk_waf_throttled():
                    break
                if start_ts > 0.0 and (time.time() - start_ts) > 13.5:
                    break
                cid = f"{prefix_8}{prev_day:02d}{r_no:02d}"
                r_html = cached_get_html(f"https://race.netkeiba.com/race/result.html?race_id={cid}", headers, timeout=2.5)
                if not r_html:
                    break
                parsed = parse_single_race_result_for_bias(r_html, target_track_type)
                if parsed is None and r_no == 11:
                    break
                if parsed:
                    collected_top3.extend(parsed)
                    sampled_prev_day += 1

        total_sampled_races = sampled_same_day + sampled_prev_day

        if total_sampled_races < 1 or len(collected_top3) < 3:
            if target_track_type == "ダ" and track_cond in ["稍", "重", "不"]:
                return (
                    "前残り (逃げ・先行有利)", "中", "auto_detected",
                    f"✅ バイアス自動推定 [ダート{track_cond}馬場]: 砂が締まり脚抜きが良いため『前残り（逃げ・先行有利）』を初期セットしました。"
                )
            if target_track_type == "芝" and day_num <= 2 and rail_code in ["A", "B"]:
                return (
                    "イン前有利 (1〜4枠・先行)", "弱", "auto_detected",
                    f"✅ バイアス自動推定 [開催{day_num}日目・{rail_code}コース開幕週]: 芝保護状態につき『イン前有利（強度:弱）』を初期セットしました。{rail_suffix}"
                )
            return (
                "フラット", "中", "manual_required",
                f"⚠️ 参照できる当日・前日の同コース確定結果がまだないため、トラックバイアスは手動で設定してください。{rail_suffix}"
            )

        total_horses = len(collected_top3)
        inner_rate = sum(1 for x in collected_top3 if x["waku"] <= 4) / float(total_horses)
        outer_rate = sum(1 for x in collected_top3 if x["waku"] >= 5) / float(total_horses)

        valid_pass = [x["last_corner"] for x in collected_top3 if x["last_corner"] > 0]
        if valid_pass:
            front_rate = sum(1 for p in valid_pass if p <= 4) / float(len(valid_pass))
            closer_rate = sum(1 for p in valid_pass if p >= 6) / float(len(valid_pass))
        else:
            front_rate, closer_rate = 0.5, 0.5

        detected_bias = "フラット"
        detected_strength = "中"

        if inner_rate >= 0.58 and front_rate >= 0.55:
            detected_bias = "イン前有利 (1〜4枠・先行)"
            detected_strength = "極端" if (inner_rate >= 0.70 and front_rate >= 0.65) else ("中" if (inner_rate >= 0.63 or front_rate >= 0.60) else "弱")
        elif outer_rate >= 0.58 and closer_rate >= 0.50:
            detected_bias = "外差し有利 (5〜8枠・差し追込)"
            detected_strength = "極端" if (outer_rate >= 0.70 and closer_rate >= 0.60) else ("中" if (outer_rate >= 0.63 or closer_rate >= 0.55) else "弱")
        elif front_rate >= 0.65:
            detected_bias = "前残り (逃げ・先行有利)"
            detected_strength = "極端" if front_rate >= 0.78 else "中"
        elif closer_rate >= 0.60:
            detected_bias = "差し有利 (外伸び)"
            detected_strength = "極端" if closer_rate >= 0.72 else "中"
        elif inner_rate >= 0.65:
            detected_bias = "内枠有利 (インベタ)"
            detected_strength = "極端" if inner_rate >= 0.75 else "中"
        elif outer_rate >= 0.65:
            detected_bias = "外枠有利"
            detected_strength = "極端" if outer_rate >= 0.75 else "中"

        source_label = f"当日{sampled_same_day}鞍" if sampled_same_day > 0 else f"前日{sampled_prev_day}鞍"
        summary_msg = (
            f"✅ バイアス自動判定 [{source_label} / 上位{total_horses}頭集計]："
            f"内枠率{int(inner_rate*100)}%・4角4番手以内率{int(front_rate*100)}% ➔ "
            f"『{detected_bias}（強度:{detected_strength}）』を自動セットしました。{rail_suffix}"
        )
        return detected_bias, detected_strength, "auto_detected", summary_msg
    except Exception:
        return "フラット", "中", "manual_required", "⚠️ トラックバイアスは手動で設定してください。"

# ====== ここまで main.py [Part 2/3] ======
# ====== main.py [Part 3/3] B案24特徴量LightGBM対応・近走横並びタイム差・Netkeiba規制恒久対策版 ======

class HorseData(BaseModel):
    wakuban: float
    umaban: float
    bamei: str = ""
    kishu: str = "不明"
    odds: float = 0.0
    kinryou: float
    bataijuu: float = 480.0
    weight_change: float = 0.0
    condition_override: str = "1.00"
    condition_reason: Optional[str] = ""
    training_rank: Optional[str] = "B"
    rotation_mult: Optional[float] = 1.00
    rotation_label: Optional[str] = ""
    zenso_chakujun: float = 8.0
    avg_agari: float = 35.0
    kyakushitsu: float = 2.0
    shussou_kaisuu: float = 0.0
    pci: Optional[float] = 50.0
    pci_type: Optional[str] = "B"


class RaceRequest(BaseModel):
    race_id: str
    horses: List[HorseData]
    course_type: str
    distance: int
    weather: str
    track_condition: str
    expected_pace: str = "M_JIRIKI"
    track_bias: str = "フラット"
    bias_strength: str = "中"
    cushion_value: float = 9.5


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "Keiba Simulator API is running.",
        "model_features": int(model.num_feature()),
        "waf_throttled": is_nk_waf_throttled(),
        "proxy_enabled": bool(os.environ.get("NETKEIBA_PROXY_URL", "").strip()),
    }


def extract_b_option_lgb_features(bamei_clean: str, target_distance: int) -> Dict[str, float]:
    """
    B案（24特徴量モデル）用の追加6特徴量を、最新DB＋5走柱補完履歴から算出する。
    """
    recs = get_active_horse_records(bamei_clean)
    if not recs:
        return {
            "前走着差_秒": 1.0,
            "近3走_平均着差_秒": 1.0,
            "前走クラス格": 0.72,
            "近3走_最高クラス格": 0.72,
            "近3走_平均上がり順位": 8.0,
            "前走距離差": 0.0,
        }

    recent3 = recs[-3:]

    margins = []
    cfs = []
    ag_rks = []
    for r in recent3:
        mg = float(np.clip(infer_margin_seconds(r), 0.0, 3.0))
        margins.append(mg)

        cf_raw = r.get("class_factor")
        if cf_raw is not None:
            try:
                cf_v = float(cf_raw)
            except Exception:
                cf_v = float(infer_class_factor(r))
        else:
            cf_v = float(infer_class_factor(r))
        cfs.append(cf_v)

        ar_raw = r.get("agari_rank", 99)
        try:
            ar_i = int(float(ar_raw))
            if 1 <= ar_i <= 18:
                ag_rks.append(float(ar_i))
        except Exception:
            pass

    prev_dist = target_distance
    m_d = re.search(r"(\d{3,4})", str(recent3[-1].get("course", "")))
    if m_d:
        prev_dist = int(m_d.group(1))

    return {
        "前走着差_秒": round(margins[-1], 3) if margins else 1.0,
        "近3走_平均着差_秒": round(float(np.mean(margins)), 3) if margins else 1.0,
        "前走クラス格": round(cfs[-1], 3) if cfs else 0.72,
        "近3走_最高クラス格": round(float(max(cfs)), 3) if cfs else 0.72,
        "近3走_平均上がり順位": round(float(np.mean(ag_rks)), 2) if ag_rks else 8.0,
        "前走距離差": float(target_distance - prev_dist),
    }


@app.get("/fetch_race/{race_id}")
def fetch_race(race_id: str):
    start_ts = time.time()
    clean_race_id = re.sub(r'\D', '', str(race_id or ""))
    if not clean_race_id:
        return {"status": "error", "message": "有効なレースID（半角数字12桁）を入力してください"}

    headers = {
        "User-Agent": _NK_USER_AGENTS[0],
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
        "Referer": "https://race.netkeiba.com/top/",
    }
    target_url = f"https://race.netkeiba.com/race/shutuba.html?race_id={clean_race_id}"

    # Part 2/3 の恒久対策済み cached_get_html へ一本化（レート制御・自動リトライ・TTL/staleキャッシュ・プロキシ対応）
    html = cached_get_html(target_url, headers, timeout=8.0, use_cache=True)
    if html and ("HorseList" not in html and "馬番" not in html):
        html = cached_get_html(target_url, headers, timeout=8.0, use_cache=False)

    if not html or ("HorseList" not in html and "馬番" not in html):
        err_detail = _NK_LAST_ERROR or "馬表データなし"
        return {
            "status": "error",
            "message": f"出馬表を取得できませんでした（原因: {err_detail}）。Netkeiba側の一時規制の可能性があります。1〜2分置いて再試行してください。"
        }

    try:
        title_match = re.search(r'<title>(.*?)</title>', html)
        race_name = title_match.group(1).split("|")[0].strip() if title_match else "レース不明"
        target_race_date = extract_target_race_date(html)
        rail_code, rail_msg = extract_course_rail_info(html)

        place_code = clean_race_id[4:6] if len(clean_race_id) >= 6 else '05'
        place_dict = {'01':'札幌', '02':'函館', '03':'福島', '04':'新潟', '05':'東京', '06':'中山', '07':'中京', '08':'京都', '09':'阪神', '10':'小倉'}
        place_name = place_dict.get(place_code, "地方/海外")

        track_type, distance, weather, track_condition = "芝", 2000, "晴", "良"
        match_track = re.search(r'(芝|ダ|障害)(?:専門)?(\d{3,4})m', html)
        if match_track:
            track_type = "障" if match_track.group(1) == "障害" else match_track.group(1)
            distance = int(match_track.group(2))

        m_weather = re.search(r'天候\s*:\s*(晴|曇|小雨|雨|小雪|雪)', html)
        if m_weather:
            w_val = m_weather.group(1)
            weather = w_val if w_val in ["晴", "曇", "雨", "小雨"] else "曇"

        m_cond = re.search(r'(?:芝|ダート|馬場)\s*:\s*(良|稍重|稍|重|不良|不)', html)
        if m_cond:
            c_val = m_cond.group(1)
            track_condition = "稍" if c_val == "稍重" else ("不" if c_val == "不良" else c_val)

        first_corner_type = get_first_corner_type(place_code, track_type, distance)

        raw_horse_rows = re.findall(r'<tr([^>]*class="[^"]*HorseList[^"]*"[^>]*)>(.*?)</tr>', html, re.DOTALL | re.IGNORECASE)
        horse_blocks = [
            row_body for tr_attrs, row_body in raw_horse_rows
            if "cancel" not in tr_attrs.lower()
        ]

        bamei_to_umaban: Dict[str, int] = {}
        umaban_to_bamei: Dict[int, str] = {}
        bamei_list: List[str] = []
        for block in horse_blocks:
            try:
                u_m = re.search(r'<td[^>]*class="[^"]*(?:Umaban)[^"]*"[^>]*>(.*?)</td>', block, re.IGNORECASE | re.DOTALL)
                u_str = re.sub(r'<[^>]*>', '', u_m.group(1)).strip() if u_m else ""
                if not u_str.isdigit(): continue
                u_num = int(u_str)
                b_m = re.search(r'<a[^>]*href="[^"]*horse/\d+[^"]*"[^>]*>(.*?)</a>', block, re.IGNORECASE | re.DOTALL)
                if not b_m: b_m = re.search(r'<span[^>]*class="[^"]*HorseName[^"]*"[^>]*>(.*?)</span>', block, re.IGNORECASE | re.DOTALL)
                if b_m:
                    b_str = _normalize_horse_name_key(re.sub(r'<[^>]*>', '', b_m.group(1)))
                    if b_str:
                        bamei_to_umaban[b_str] = u_num
                        umaban_to_bamei[u_num] = b_str
                        bamei_list.append(b_str)
            except:
                continue

        past_merged_ok, merged_cnt = fetch_and_merge_shutuba_past(
            clean_race_id, headers, bamei_list, umaban_to_bamei=umaban_to_bamei
        )
        hybrid_odds_map, result_weight_map, odds_status, odds_msg = fetch_hybrid_odds_and_result_weights(
            clean_race_id, html, headers, bamei_to_umaban
        )

        def get_auto_kyakushitsu(bamei_str, target_dist):
            try:
                records = get_active_horse_records(bamei_str)
                if not records: return 2.0
                recent_recs = records[-5:]
                weighted_pos = []
                weights = []
                prev_dist = target_dist
                for idx_r, r in enumerate(recent_recs):
                    passing = str(r.get('passing', ''))
                    if passing and passing != '-':
                        nums = [int(x) for x in passing.split('-') if x.strip().isdigit()]
                        if nums:
                            pos_val = nums[0] * 0.4 + nums[-1] * 0.6
                            w = 2.2 if idx_r >= len(recent_recs) - 2 else 1.0
                            weighted_pos.append(pos_val)
                            weights.append(w)
                    if idx_r == len(recent_recs) - 1:
                        m_d = re.search(r'(\d{3,4})', str(r.get('course', '')))
                        if m_d: prev_dist = int(m_d.group(1))
                if not weighted_pos: return 2.0
                avg_pos = float(np.average(weighted_pos, weights=weights))
                if target_dist - prev_dist >= 300:
                    avg_pos = max(1.0, avg_pos - 1.0)
                if avg_pos <= 2.4: return 1.0
                elif avg_pos <= 6.2: return 2.0
                elif avg_pos <= 10.5: return 3.0
                else: return 4.0
            except:
                return 2.0

        course_key = f"{place_code}_{track_type}_{distance}"
        c_stats = course_history_db.get(course_key, {})
        top3_up_list = c_stats.get('top3_up', [])
        base_req_up = float(np.mean(top3_up_list)) if top3_up_list else (37.5 if track_type == "ダ" else 34.8)

        horses_data = []
        any_weight_announced = False

        for block in horse_blocks:
            try:
                u_m = re.search(r'<td[^>]*class="[^"]*(?:Umaban)[^"]*"[^>]*>(.*?)</td>', block, re.IGNORECASE | re.DOTALL)
                u_str = re.sub(r'<[^>]*>', '', u_m.group(1)).strip() if u_m else ""
                if not u_str.isdigit(): continue
                umaban = int(u_str)

                waku_m = re.search(r'<td[^>]*class="[^"]*(?:Waku)[^"]*"[^>]*>(.*?)</td>', block, re.IGNORECASE | re.DOTALL)
                waku_str = re.sub(r'<[^>]*>', '', waku_m.group(1)).strip() if waku_m else ""
                wakuban = int(waku_str) if waku_str.isdigit() else 0

                bamei = umaban_to_bamei.get(umaban, f"馬番{umaban}")

                kishu = "不明"
                k_m = re.search(r'<td[^>]*class="[^"]*Jockey[^"]*"[^>]*>(.*?)</td>', block, re.IGNORECASE | re.DOTALL)
                if not k_m: k_m = re.search(r'<a[^>]*href="[^"]*jockey/\d+[^"]*"[^>]*>(.*?)</a>', block, re.IGNORECASE | re.DOTALL)
                if k_m:
                    k_str = re.sub(r'<[^>]*>', '', k_m.group(1)).strip()
                    if k_str: kishu = re.sub(r'[\r\n\t\s]+', '', k_str)

                kinryou = 55.0
                kin_matches = re.findall(r'<td[^>]*>\s*(4[8-9](?:\.\d)?|5[0-9](?:\.\d)?|6[0-2](?:\.\d)?)\s*</td>', block)
                if kin_matches:
                    try: kinryou = float(kin_matches[0])
                    except: pass

                odds = hybrid_odds_map.get(umaban, 10.0)
                if umaban not in hybrid_odds_map:
                    o_m = re.search(r'<span[^>]*id="odds[^>]*>(.*?)</span>', block, re.IGNORECASE | re.DOTALL)
                    if o_m:
                        o_str = re.sub(r'<[^>]*>', '', o_m.group(1)).strip().replace(',', '')
                        try:
                            val_o = float(o_str)
                            if val_o >= 1.0: odds = val_o
                        except:
                            pass

                weight_val, change_val, weight_announced = 480.0, 0.0, False
                w_m = re.search(r'<td[^>]*class="[^"]*Weight[^"]*"[^>]*>(.*?)</td>', block, re.IGNORECASE | re.DOTALL)
                if w_m:
                    w_str = re.sub(r'<[^>]*>', '', w_m.group(1)).strip()
                    m_weight = re.search(r'(\d{3})\s*\(([+-]?\d+)\)', w_str)
                    if m_weight:
                        weight_val, change_val = float(m_weight.group(1)), float(m_weight.group(2))
                        weight_announced = True
                        any_weight_announced = True
                    elif (m_w2 := re.search(r'(\d{3})', w_str)):
                        weight_val = float(m_w2.group(1))

                if not weight_announced and umaban in result_weight_map:
                    weight_val, change_val = result_weight_map[umaban]
                    weight_announced = True
                    any_weight_announced = True

                h_pci, h_pci_type = get_horse_pci_stats(bamei)
                zenso, agari_opt, kaisuu, power_score, makuri_flag = get_horse_real_stats(bamei)
                agari_display = agari_opt if agari_opt is not None else round(base_req_up, 2)
                early_3f_sec = estimate_horse_early_3f_speed(bamei, distance)

                auto_cond_code, auto_cond_reason = infer_auto_condition_override(
                    bamei, weight_val, change_val, weight_announced, zenso, power_score, kaisuu
                )
                default_cushion = 8.6 if (track_type == "芝" and track_condition in ["稍", "重", "不"]) else 9.5
                _, _, ped_summary, dist_badges = evaluate_pedigree_and_distance_aptitude(
                    bamei, track_type, distance, track_condition, default_cushion, "M_JIRIKI"
                )
                _, _, overseas_badges, is_foreign_trained = evaluate_overseas_g1_aptitude(bamei)
                _, course_badges = evaluate_course_turn_and_slope_aptitude(
                    bamei, place_code, track_type, distance
                )
                _, rebound_badges = evaluate_rebound_and_class_transition(
                    bamei, distance, odds, target_track_cond=track_condition, cushion_val=default_cushion, expected_pace="M_JIRIKI"
                )
                _, physique_badges = evaluate_physique_and_load_balance(
                    bamei, weight_val, kinryou, auto_cond_code, track_type, track_condition, default_cushion, place_code
                )

                # 海外戦起因の誤爆バッジ（6着以下海外戦での僅差扱い・欧州斤量差）を除去
                last_recs = get_active_horse_records(bamei)
                last_is_ov = bool(last_recs and str(last_recs[-1].get("course", "")).startswith("99_"))
                if last_is_ov:
                    physique_badges = [b for b in physique_badges if "前走比斤量減" not in b]
                    if zenso >= 6.0:
                        rebound_badges = [b for b in rebound_badges if "前走重賞僅差" not in b]
                if is_foreign_trained:
                    physique_badges = [b for b in physique_badges if "小柄" not in b]

                rot_mult, rot_label = evaluate_rotation_aptitude(
                    bamei, target_race_date, power_score, distance
                )
                _, gear_label = evaluate_lap_gear_aptitude(
                    bamei, track_type, distance, default_cushion, track_condition, "M_JIRIKI",
                    req_up_sec=base_req_up, power_score=power_score, makuri_flag=makuri_flag
                )

                extra_preview = " ".join(overseas_badges + dist_badges + course_badges + rebound_badges + physique_badges)
                reason_parts = [x for x in [extra_preview, auto_cond_reason, rot_label, gear_label, ped_summary] if x]
                history_details = build_horse_history_details(bamei, place_dict)

                horses_data.append({
                    "wakuban": wakuban,
                    "umaban": umaban, "bamei": bamei, "kishu": kishu,
                    "odds": odds, "kinryou": kinryou,
                    "bataijuu": weight_val, "weight_change": change_val,
                    "condition_override": auto_cond_code,
                    "condition_reason": " / ".join(reason_parts),
                    "training_rank": "B",
                    "rotation_mult": round(rot_mult, 3),
                    "rotation_label": rot_label,
                    "zenso_chakujun": zenso, "avg_agari": agari_display,
                    "kyakushitsu": get_auto_kyakushitsu(bamei, distance),
                    "shussou_kaisuu": kaisuu,
                    "pci": h_pci, "pci_type": h_pci_type,
                    "makuri_flag": makuri_flag,
                    "early_3f_sec": early_3f_sec,
                    "power_score": round(power_score, 3),
                    "history_details": history_details
                })
            except:
                continue

        horses_data = sorted(horses_data, key=lambda x: x['umaban'])
        total_h = len(horses_data)
        avg_kinryou_fetch = float(np.mean([h["kinryou"] for h in horses_data])) if horses_data else 55.5

        for h in horses_data:
            if not h["wakuban"] or h["wakuban"] <= 0:
                h["wakuban"] = calc_jra_wakuban(h["umaban"], total_h)

        # 近走限定・出場馬間の相対タイム差＆メンバー濃度評価をプレビュー反映
        recent_rel_map = evaluate_recent_field_relative_performance(
            horses_data, target_race_date, track_type, distance
        )
        for h in horses_data:
            rel_info = recent_rel_map.get(h["bamei"], {})
            if rel_info.get("badge"):
                h["condition_reason"] = f"{rel_info['badge']} / {h['condition_reason']}"

        valid_odds_h = [h for h in horses_data if h.get("odds", 0) > 1.0]
        fav5 = sorted(valid_odds_h, key=lambda x: x["odds"])[:5] if len(valid_odds_h) >= 5 else horses_data[:5]
        fav_closer_skew = sum(1 for h in fav5 if int(round(h.get("kyakushitsu", 2))) >= 3) >= 4

        early_info_preview = [
            {"umaban": h["umaban"], "wakuban": h["wakuban"], "kyakushitsu": int(round(h["kyakushitsu"])), "early_3f": h.get("early_3f_sec", 35.8)}
            for h in horses_data
        ]
        by_power = sorted(horses_data, key=lambda x: x.get("power_score", 0.5), reverse=True)
        p_gap = (by_power[0]["power_score"] - by_power[1]["power_score"]) * 25.0 if len(by_power) >= 2 else 0.0
        for h in horses_data:
            p_rank = next((i + 1 for i, x in enumerate(by_power) if x["umaban"] == h["umaban"]), 99)
            _, preview_badges, _ = evaluate_box_in_and_lead_risk(
                h["wakuban"], h["umaban"], h["kyakushitsu"], h["odds"], h["kinryou"],
                p_rank, p_gap, total_h, early_info_preview, track_type, distance, 9.5,
                track_cond=track_condition, fav_closer_skew=fav_closer_skew,
                first_corner_type=first_corner_type, avg_kinryou=avg_kinryou_fetch
            )
            if preview_badges:
                h["condition_reason"] = f"{' '.join(preview_badges)} / {h['condition_reason']}"

        rpci, rpci_type, _ = get_course_rpci_stats(course_key)

        reference_benchmarks = fetch_reference_race_benchmarks(
            clean_race_id, headers, c_stats, track_type, distance, race_name=race_name, start_ts=start_ts
        )
        auto_pace, pace_status, pace_msg = auto_detect_expected_pace(
            horses_data, rpci, track_condition=track_condition, course_type=track_type
        )
        auto_bias, auto_strength, bias_status, bias_msg = auto_detect_track_bias(
            clean_race_id, track_type, html, rail_code=rail_code, rail_msg=rail_msg,
            track_cond=track_condition, start_ts=start_ts
        )

        elapsed_sec = round(time.time() - start_ts, 1)
        waf_note = " ※規制回避省通信モード稼働中" if is_nk_waf_throttled() else ""
        db_merge_note = f" [5走柱全頭照合・近走横並びタイム差:{merged_cnt}頭 / 取得{elapsed_sec}秒{waf_note}]" if past_merged_ok else f" [サーバーDB使用 / {elapsed_sec}秒{waf_note}]"
        weight_status = "auto_detected" if any_weight_announced else "manual_required"
        weight_msg = f"✅ 📏近走横並びタイム差・🌍海外G1補填・🏇世界名手・B案24特徴量AIデータを自動セットしました。{db_merge_note}"

        return {
            "status": "success", "race_name": race_name, "place_name": place_name,
            "course_type": track_type, "distance": distance,
            "weather": weather, "track_condition": track_condition,
            "course_rail_code": rail_code, "course_rail_message": rail_msg,
            "rpci": rpci, "rpci_type": rpci_type,
            "recommended_pace": auto_pace,
            "auto_track_bias": auto_bias, "auto_bias_strength": auto_strength,
            "reference_benchmarks": reference_benchmarks,
            "auto_status": {
                "odds_status": odds_status, "odds_message": odds_msg,
                "pace_status": pace_status, "pace_message": pace_msg,
                "bias_status": bias_status, "bias_message": bias_msg,
                "weight_status": weight_status, "weight_message": weight_msg
            },
            "horses": horses_data
        }
    except Exception as e:
        return {"status": "error", "message": f"パース処理エラー: {str(e)}"}


def get_time_limit_multiplier(horse_name, course_type, current_distance, expected_standard_time, cushion_val, track_cond):
    is_wet_turf = (course_type == "芝") and ((track_cond in ["稍", "重", "不"]) or (cushion_val < 8.9))
    if is_wet_turf or current_distance >= 2500:
        return 1.00

    h_records = get_active_horse_records(horse_name)
    if not h_records:
        return 1.00

    jra_records = [r for r in h_records[-8:] if not str(r.get('course', '')).startswith('99_')]
    if not jra_records:
        return 1.00

    total_runs = len(h_records)
    has_sharp_agari = False
    for r in jra_records[-5:]:
        try:
            up_v = float(r.get('up', 99.0))
            ag_rk = int(r.get('agari_rank', 99))
            rk = float(r.get('rank', 99))
            mg = infer_margin_seconds(r)
            if ((course_type == "芝" and 30.5 <= up_v <= 33.9 and rk <= 5.0 and mg <= 0.50) or (ag_rk <= 2 and rk <= 4.0)):
                has_sharp_agari = True
                break
        except:
            continue

    cur_halons = current_distance / 200.0
    same_dist_diffs = []
    adjacent_diffs = []
    allowed_conds = ['良', '稍', '重', '不'] if course_type == "ダ" else ['良', '稍']

    for r in jra_records:
        r_c = str(r.get('course', ''))
        r_cond = str(r.get('cond', ''))
        if course_type not in r_c or r_cond not in allowed_conds:
            continue

        m = re.search(r'(\d{3,4})', r_c)
        if not m:
            continue
        dist = int(m.group(1))

        raw_t = str(r.get('time', ''))
        if not is_plausible_race_time(raw_t, dist):
            continue
        t_sec = parse_time_to_seconds(raw_t)
        if t_sec is None:
            continue

        single_pci = calc_single_pci(r_c, raw_t, r.get('up', ''))
        slow_pace_allowance = min(1.2, (single_pci - 51.0) * 0.22) if (single_pci is not None and single_pci >= 51.5) else 0.0
        effective_t_sec = t_sec - slow_pace_allowance

        if dist == current_distance:
            same_dist_diffs.append((effective_t_sec - expected_standard_time) / cur_halons)
        elif 0 < abs(dist - current_distance) <= 400:
            adj_stats = course_history_db.get(r_c, {})
            adj_std = adj_stats.get('standard_time')
            if adj_std is not None:
                adj_diff = (effective_t_sec - float(adj_std)) / (dist / 200.0)
            else:
                halon_gap = (current_distance - dist) / 200.0
                pace_penalty = halon_gap * 0.45 if halon_gap > 0 else halon_gap * 0.35
                projected_time = (effective_t_sec * (current_distance / dist)) + pace_penalty
                adj_diff = (projected_time - expected_standard_time) / cur_halons
            adjacent_diffs.append(adj_diff)

    best_diff = min(same_dist_diffs) if same_dist_diffs else (min(adjacent_diffs) if adjacent_diffs else None)
    if best_diff is None:
        return 1.00

    is_high_speed = (cushion_val >= 9.5) or (course_type == "ダ" and track_cond in ["稍", "重", "不"])
    if best_diff <= -0.02: mult = 1.025 if is_high_speed else 1.01
    elif best_diff <= 0.06: mult = 1.00
    elif best_diff <= 0.11: mult = 0.97 if is_high_speed else 0.99
    elif best_diff <= 0.16: mult = 0.94 if is_high_speed else 0.97
    else: mult = 0.92 if is_high_speed else 0.95

    if total_runs <= 4 or has_sharp_agari:
        mult = max(mult, 0.97)
    return round(mult, 3)


def apply_soft_cap_multiplier(raw_mult: float) -> float:
    if raw_mult > 1.18:
        excess = raw_mult - 1.18
        return 1.18 + 0.22 * math.tanh(excess / 0.22)
    if raw_mult < 0.84:
        deficit = 0.84 - raw_mult
        return 0.84 - 0.12 * math.tanh(deficit / 0.12)
    return raw_mult


def calculate_stage1_pure_score(
    raw_lgb_pred_neutral: float,
    horse: HorseData,
    power_score: float,
    time_diff_base: float,
    stage1_ped_mult: float = 1.0,
    odds_available: bool = True,
    recent_rel_mult: float = 1.0
) -> float:
    # 大敗（前走6着以下）の最後方ポツン上りによる不当な上り加点を抑制
    if horse.zenso_chakujun >= 6.0 and power_score < 0.78:
        agari_factor = 1.005 if time_diff_base <= -0.3 else (0.975 if time_diff_base >= 0.6 else 1.0)
    else:
        agari_factor = 1.028 if time_diff_base <= -0.3 else (1.012 if time_diff_base <= 0.0 else (0.970 if time_diff_base >= 0.6 else 1.0))

    if odds_available and horse.odds > 1.0:
        market_prob = min(0.55, 0.80 / float(horse.odds))
        base_s1 = (raw_lgb_pred_neutral * 0.34) + (power_score * 0.48) + (market_prob * 0.18)
    else:
        base_s1 = (raw_lgb_pred_neutral * 0.42) + (power_score * 0.58)
    return float(base_s1 * agari_factor * stage1_ped_mult * recent_rel_mult)


def calculate_comprehensive_score(
    raw_lgb_pred, horse, power_score, makuri_flag, h_pci, h_pci_type, time_diff,
    expected_pace, track_bias, bias_strength, cushion_value, course_rpci,
    time_limit_mult, stage2_ped_mult: float = 1.0, rotation_mult: float = 1.0,
    training_mult: float = 1.0, stage1_rank: int = 99, total_horses: int = 16,
    track_condition: str = "良", course_type: str = "芝", tactical_mult: float = 1.0,
    gear_mult: float = 1.0, jockey_mult: float = 1.0, course_turn_mult: float = 1.0,
    rebound_mult: float = 1.0, physique_mult: float = 1.0, matchup_mult: float = 1.0,
    distance: int = 2000, odds_available: bool = True, avg_kinryou: float = 55.5
):
    if odds_available and horse.odds > 1.0:
        market_prob = min(0.55, 0.80 / float(horse.odds))
        if expected_pace in ["M_JIRIKI", "M"]:
            base_ability = (raw_lgb_pred * 0.36) + (power_score * 0.44) + (market_prob * 0.20)
        else:
            base_ability = (raw_lgb_pred * 0.40) + (power_score * 0.40) + (market_prob * 0.20)
    else:
        if expected_pace in ["M_JIRIKI", "M"]:
            base_ability = (raw_lgb_pred * 0.45) + (power_score * 0.55)
        else:
            base_ability = (raw_lgb_pred * 0.50) + (power_score * 0.50)

    kyaku = int(round(horse.kyakushitsu))
    waku = horse.wakuban
    is_wet_turf = (course_type == "芝") and ((track_condition in ["稍", "重", "不"]) or (cushion_value <= 8.9))
    is_wet_dirt = (course_type == "ダ") and (track_condition in ["稍", "重", "不"])
    is_fast_cushion = (course_type == "芝" and cushion_value >= 9.5 and track_condition == "良")
    is_elite_jiriki = (stage1_rank <= 3) or (power_score >= 0.78)

    pace_mult = 1.0
    if expected_pace in ["S_YOIDON", "S"]:
        if is_wet_turf:
            pace_mult *= 1.06 if h_pci_type in ["A", "B"] else 0.97
        else:
            pace_mult *= 1.10 if h_pci_type == "C" else (1.00 if h_pci_type == "B" else 0.93)
        if kyaku == 1: pace_mult *= 1.07
        elif kyaku == 2: pace_mult *= 1.08
        elif kyaku == 3: pace_mult *= 1.03
        elif kyaku == 4: pace_mult *= 0.90
        if not is_wet_turf and kyaku >= 2:
            if time_diff <= -0.3: pace_mult *= 1.05
            elif time_diff <= 0.1: pace_mult *= 1.02
            elif time_diff >= 0.6: pace_mult *= 0.96

    elif expected_pace == "S_LONSPA":
        if 49.0 <= h_pci <= 54.5: pace_mult *= 1.09
        elif h_pci_type == "C": pace_mult *= 1.03
        else: pace_mult *= 0.97
        if kyaku == 1: pace_mult *= 0.99
        elif kyaku == 2: pace_mult *= 1.07
        elif kyaku == 3: pace_mult *= 1.08
        elif kyaku == 4: pace_mult *= 0.96
        if makuri_flag: pace_mult *= 1.06
        if is_fast_cushion and kyaku >= 2:
            if time_diff <= -0.25: pace_mult *= 1.04
            elif time_diff >= 0.45: pace_mult *= 0.965

    elif expected_pace in ["M_JIRIKI", "M"]:
        if is_wet_turf:
            if h_pci <= 50.5: pace_mult *= 1.06
            elif h_pci_type == "C": pace_mult *= 0.96
        else:
            if h_pci_type == "B": pace_mult *= 1.05
            elif h_pci_type == "C" and is_fast_cushion: pace_mult *= 1.04
            else: pace_mult *= 0.99

        if is_wet_dirt:
            if kyaku == 1: pace_mult *= 1.06
            elif kyaku == 2: pace_mult *= 1.08
            elif kyaku == 3: pace_mult *= 1.01
            else: pace_mult *= 0.91
        else:
            if kyaku == 1: pace_mult *= 0.99
            elif kyaku == 2: pace_mult *= 1.06
            elif kyaku == 3: pace_mult *= 1.06
            elif kyaku == 4: pace_mult *= 0.98 if is_elite_jiriki else 0.94

        if power_score >= 0.72: pace_mult *= 1.05
        # 逃げ馬は自分でペースを作るため上りが遅くなりやすく、上り差減点を免除
        if is_fast_cushion and kyaku >= 2:
            if time_diff <= -0.30: pace_mult *= 1.045
            elif time_diff <= -0.05: pace_mult *= 1.020
            elif time_diff >= 0.35: pace_mult *= 0.965

    elif expected_pace == "M_LONSPA":
        if 46.0 <= h_pci <= 51.5: pace_mult *= 1.09
        elif h_pci_type == "A": pace_mult *= 1.06
        else: pace_mult *= 0.95
        if kyaku == 1: pace_mult *= 0.94
        elif kyaku == 2: pace_mult *= 1.05
        elif kyaku == 3: pace_mult *= 1.08
        elif kyaku == 4: pace_mult *= 1.02
        if makuri_flag: pace_mult *= 1.05

    elif expected_pace in ["H_MAEKUZURE", "H"]:
        if h_pci_type == "A": pace_mult *= 1.12
        elif h_pci_type == "B": pace_mult *= 1.03
        else: pace_mult *= 0.93
        if kyaku == 1: pace_mult *= 0.86
        elif kyaku == 2: pace_mult *= 0.95
        elif kyaku == 3: pace_mult *= 1.08
        elif kyaku == 4: pace_mult *= 1.11

    kinryou_mult = 1.00
    kinryou_diff = float(horse.kinryou) - float(avg_kinryou)
    if distance >= 2000 or is_wet_turf:
        if kinryou_diff >= 1.5 and kyaku >= 3:
            kinryou_mult = 0.976
        elif kinryou_diff >= 2.0:
            kinryou_mult = 0.982
        elif kinryou_diff <= -1.5 and kyaku <= 2:
            kinryou_mult = 1.018
        elif kinryou_diff <= -2.0:
            kinryou_mult = 1.015

    bias_mult = 1.0
    boost = 1.03 if bias_strength == "弱" else (1.15 if bias_strength == "極端" else 1.08)
    nerf = 0.97 if bias_strength == "弱" else (0.80 if bias_strength == "極端" else 0.92)
    half_boost = 1.0 + (boost - 1.0) * 0.5
    half_nerf = 1.0 - (1.0 - nerf) * 0.5

    if track_bias == "イン前有利 (1〜4枠・先行)":
        if waku <= 4 and kyaku <= 2: bias_mult = boost
        elif (waku <= 4 and kyaku == 3) or (waku == 5 and kyaku <= 2): bias_mult = half_boost
        elif waku >= 6 and kyaku >= 3: bias_mult = nerf
        elif waku >= 6 or kyaku == 4: bias_mult = half_nerf
    elif track_bias == "外差し有利 (5〜8枠・差し追込)":
        if waku >= 5 and kyaku >= 3: bias_mult = boost
        elif (waku >= 5 and kyaku == 2) or (waku <= 4 and kyaku >= 3): bias_mult = half_boost
        elif waku <= 3 and kyaku <= 2: bias_mult = nerf
        elif waku <= 4 and kyaku == 1: bias_mult = half_nerf
    elif track_bias == "前残り (逃げ・先行有利)":
        bias_mult = boost if kyaku <= 2 else nerf
    elif track_bias == "差し有利 (外伸び)":
        bias_mult = boost if kyaku >= 3 else nerf
    elif track_bias == "内枠有利 (インベタ)":
        bias_mult = boost if waku <= 3 else (half_boost if waku == 4 else (nerf if waku >= 6 else 1.0))
    elif track_bias == "外枠有利":
        bias_mult = boost if waku >= 6 else (half_boost if waku == 5 else (nerf if waku <= 3 else 1.0))

    if is_elite_jiriki and bias_mult < 1.0:
        bias_mult = 1.0 - (1.0 - bias_mult) * 0.42
        if total_horses >= 15 and waku >= 6 and kyaku >= 3:
            bias_mult = max(bias_mult, 0.985)

    condition_mult = 1.00
    try:
        condition_mult = float(horse.condition_override)
    except:
        pass

    combined_cond_mult = condition_mult * rotation_mult * training_mult * kinryou_mult * rebound_mult * physique_mult * matchup_mult
    total_mult = (
        pace_mult
        * bias_mult
        * time_limit_mult
        * combined_cond_mult
        * stage2_ped_mult
        * tactical_mult
        * gear_mult
        * jockey_mult
        * course_turn_mult
    )

    soft_capped_mult = apply_soft_cap_multiplier(total_mult)

    return base_ability * soft_capped_mult, round(bias_mult, 3), round(pace_mult, 3), round(combined_cond_mult, 3)


def build_betting_recommendations(horses_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not horses_data:
        return {}

    by_stage2 = sorted(horses_data, key=lambda x: (x["shisu"], x["stage1_shisu"]), reverse=True)
    by_stage1 = sorted(horses_data, key=lambda x: x["stage1_shisu"], reverse=True)

    axis_horse = None
    candidates = [
        h for h in by_stage2
        if h.get("time_limit_mult", 1.0) >= 0.96 and h.get("training_rank", "B") != "C"
    ]
    if len(candidates) >= 2:
        top1, top2 = candidates[0], candidates[1]
        if (
            top1.get("box_in_risk_level") == "HIGH_BOX_RISK"
            and top2.get("box_in_risk_level") != "HIGH_BOX_RISK"
            and (top1["shisu"] - top2["shisu"]) <= 1.2
        ):
            axis_horse = top2
        else:
            axis_horse = top1
    elif candidates:
        axis_horse = candidates[0]
    else:
        axis_horse = by_stage2[0]

    axis_umaban = axis_horse["umaban"]

    main_2nd_horses = []
    for h in by_stage2:
        u = h["umaban"]
        if u == axis_umaban:
            continue
        if h.get("condition_mult", 1.0) <= 0.88 or h.get("training_rank", "B") == "C":
            continue
        if len(main_2nd_horses) < 2 and h["shisu"] >= 52.5:
            main_2nd_horses.append(h)

    if len(main_2nd_horses) < 2:
        for h in by_stage2:
            u = h["umaban"]
            if u != axis_umaban and h not in main_2nd_horses and h.get("condition_mult", 1.0) > 0.88:
                main_2nd_horses.append(h)
                if len(main_2nd_horses) >= 2:
                    break

    if len(main_2nd_horses) < 3:
        s1_elite_cands = [
            h for h in by_stage1
            if h["umaban"] != axis_umaban
            and h not in main_2nd_horses
            and h.get("condition_mult", 1.0) > 0.88
            and h.get("training_rank", "B") != "C"
            and h["stage1_rank"] <= 3
            and h["shisu"] >= 50.5
        ]
        if s1_elite_cands:
            s1_elite_cands.sort(key=lambda x: (x["shisu"], x["stage1_shisu"]), reverse=True)
            main_2nd_horses.append(s1_elite_cands[0])
        else:
            for h in by_stage2:
                u = h["umaban"]
                if u == axis_umaban or h in main_2nd_horses:
                    continue
                if h.get("condition_mult", 1.0) <= 0.88 or h.get("training_rank", "B") == "C":
                    continue
                if h["shisu"] >= 53.0 and h["stage1_shisu"] >= 51.0:
                    main_2nd_horses.append(h)
                    break

    main_2nd_umabans = [h["umaban"] for h in main_2nd_horses]

    saver_3rd_horses = []
    for h in by_stage1:
        u = h["umaban"]
        if u == axis_umaban or u in main_2nd_umabans:
            continue
        if h.get("condition_mult", 1.0) <= 0.88:
            continue

        is_jiriki_top = (h["stage1_rank"] <= 4) or (h["stage1_shisu"] >= 55.0)
        t_mult = h.get("time_limit_mult", 1.0)

        if is_jiriki_top:
            saver_3rd_horses.append(h)
            h["is_bias_victim_rescued"] = True
            h["rescue_type"] = "time_warn" if t_mult <= 0.95 else "bias_victim"
        elif (h["stage1_rank"] <= 6 or h["stage1_shisu"] >= 53.0) and t_mult >= 0.94:
            saver_3rd_horses.append(h)
            h["is_bias_victim_rescued"] = True
            h["rescue_type"] = "bias_victim"

        if len(saver_3rd_horses) >= 3:
            break

    for h in by_stage2:
        u = h["umaban"]
        if u == axis_umaban or u in main_2nd_umabans:
            continue
        has_special_badge = bool(h.get("lap_gear_label")) or any(
            any(k in b for k in [
                "海外G1", "近走横並び", "前残り", "道悪", "脚抜き", "ベスト距離", "リピーター", "巧者",
                "巻き返し", "脚余し", "早仕掛け", "良馬場替わり", "大型馬", "ロスなし",
                "非根幹", "斤量減", "2200m+"
            ])
            for b in h.get("tactical_badges", [])
        )
        if (
            h not in saver_3rd_horses
            and (
                h["shisu"] >= 52.0
                or (h["myoumi"] >= 55.5 and h["shisu"] >= 50.5)
                or (has_special_badge and h["shisu"] >= 50.0)
            )
            and h.get("condition_mult", 1.0) > 0.88
            and len(saver_3rd_horses) < 5
        ):
            h["rescue_type"] = "stage2_next"
            saver_3rd_horses.append(h)

    saver_3rd_umabans = [h["umaban"] for h in saver_3rd_horses]

    eliminated_umabans = set()
    for h in by_stage2:
        u = h["umaban"]
        if u == axis_umaban or u in main_2nd_umabans or u in saver_3rd_umabans:
            continue
        t_mult = h.get("time_limit_mult", 1.0)
        c_mult = h.get("condition_mult", 1.0)
        has_gear = bool(h.get("lap_gear_label"))

        if t_mult <= 0.93 and h["stage1_shisu"] < 49.0 and not has_gear and h["myoumi"] < 54.0:
            eliminated_umabans.add(u)
            h["role_code"] = "ELIMINATED"
            h["role_label"] = "💀 完全消し (地力下位×時計不足)"
        elif c_mult <= 0.88:
            eliminated_umabans.add(u)
            h["role_code"] = "ELIMINATED"
            h["role_label"] = "💀 完全消し (極端な馬体減/状態難)"

    for h in horses_data:
        u = h["umaban"]
        is_jiriki_top = (h["stage1_rank"] <= 4) or (h["stage1_shisu"] >= 55.0)
        t_mult = h.get("time_limit_mult", 1.0)
        h["is_jiriki_time_warn"] = bool(is_jiriki_top and t_mult <= 0.95)
        box_risk = h.get("box_in_risk_level", "NONE")

        if u == axis_umaban:
            h["role_code"] = "AXIS_1ST"
            if box_risk == "PROTECTED_STRONG":
                h["role_label"] = "👑 鉄板連軸 (不動の1強・包まれ克服圏)"
            elif box_risk in ["HIGH_BOX_RISK", "MOD_BOX_RISK"]:
                h["role_label"] = "👑 鉄板連軸 (能力1位・⚠️内枠包まれ注意)"
            else:
                h["role_label"] = "👑 鉄板連軸 (本命◎)"
        elif u in main_2nd_umabans:
            m_pos = main_2nd_umabans.index(u)
            h["role_code"] = "MAIN_2ND"
            if box_risk in ["HIGH_BOX_RISK", "MOD_BOX_RISK"]:
                h["role_label"] = "🚀 2列目本線 (⚠️内枠包まれ注意)"
            elif m_pos == 0:
                h["role_label"] = "🚀 対抗○ (単勝・1着最有力アタマ候補)"
            elif h["stage1_rank"] <= 3:
                h["role_label"] = f"🚀 2列目本線 (地力{h['stage1_rank']}位・実力裏付け)"
            elif h["myoumi"] >= 56.0 and h["odds"] >= 6.0:
                h["role_label"] = "🚀 2列目本線 (実力×妙味特注)"
            else:
                h["role_label"] = "🚀 2列目本線 (好位・バイアス合致)"
        elif u in saver_3rd_umabans:
            if h.get("rescue_type") == "time_warn":
                h["role_code"] = "SAVER_3RD_TIME_WARN"
                h["role_label"] = f"⚠️ 地力上位・持ち時計注意 (地力{h['stage1_rank']}位)"
            elif h.get("rescue_type") == "bias_victim":
                h["role_code"] = "SAVER_3RD"
                h["role_label"] = f"🛡️ 地力上位・バイアス救済 (地力{h['stage1_rank']}位)"
            else:
                h["role_code"] = "SAVER_3RD"
                h["role_label"] = "🛡️ 3列目押さえ (距離・近走比較・巻き返し特注)"
        elif u not in eliminated_umabans:
            h["role_code"] = "OTHER"
            h["role_label"] = "静観 (指数下位)"

    row1 = [axis_umaban]
    row2 = main_2nd_umabans
    row3 = main_2nd_umabans + saver_3rd_umabans

    tansho_list = [{"umaban": axis_umaban, "bamei": axis_horse["bamei"], "type": "本命単勝(◎)", "odds": axis_horse["odds"]}]
    if main_2nd_horses:
        taikou = main_2nd_horses[0]
        tansho_list.append({"umaban": taikou["umaban"], "bamei": taikou["bamei"], "type": "対抗アタマ単勝(○)", "odds": taikou["odds"]})

    cands_for_val = [
        h for h in (main_2nd_horses[1:] + saver_3rd_horses)
        if h["odds"] >= 6.0 and h["myoumi"] >= 55.5 and h["shisu"] >= 51.0
    ]
    if cands_for_val:
        value_pick = sorted(cands_for_val, key=lambda x: x["myoumi"], reverse=True)[0]
        if value_pick["umaban"] not in [x["umaban"] for x in tansho_list]:
            tansho_list.append({"umaban": value_pick["umaban"], "bamei": value_pick["bamei"], "type": "実力妙味穴単勝", "odds": value_pick["odds"]})

    fukusho_list = [{"umaban": axis_umaban, "bamei": axis_horse["bamei"], "type": "鉄板複勝軸(◎)", "odds": axis_horse["odds"]}]
    for mh in sorted(main_2nd_horses, key=lambda x: (x["myoumi"], x["shisu"]), reverse=True)[:2]:
        fukusho_list.append({"umaban": mh["umaban"], "bamei": mh["bamei"], "type": "妙味複勝", "odds": mh["odds"]})

    wide_combos = [f"{axis_umaban} - {u}" for u in row2]
    sanrenpuku_nagashi_combos = [
        f"{axis_umaban} - { sorted([row3[i], row3[j]])[0] } - { sorted([row3[i], row3[j]])[1] }"
        for i in range(len(row3)) for j in range(i + 1, len(row3))
    ]

    sanrenpuku_form_set = {
        tuple(sorted([a, b, c]))
        for a in row1 for b in row2 for c in row3 if len({a, b, c}) == 3
    }
    sanrenpuku_form_combos = [f"{t[0]} - {t[1]} - {t[2]}" for t in sorted(sanrenpuku_form_set)]

    sanrentan_nagashi_combos = [f"{axis_umaban} → {b} → {c}" for b in row3 for c in row3 if b != c]

    st_first = [axis_umaban] + main_2nd_umabans[:1]
    st_second = [axis_umaban] + main_2nd_umabans
    st_third = [axis_umaban] + row3
    sanrentan_form_combos = [
        f"{a} → {b} → {c}"
        for a in st_first for b in st_second for c in st_third
        if a != b and b != c and a != c
    ]

    eliminated_details = [
        {"umaban": h["umaban"], "bamei": h["bamei"], "reason": h["role_label"], "odds": h["odds"]}
        for h in by_stage2 if h["umaban"] in eliminated_umabans
    ]

    return {
        "formation_groups": {
            "axis_1st": [{"umaban": axis_horse["umaban"], "bamei": axis_horse["bamei"], "shisu": axis_horse["shisu"], "stage1_shisu": axis_horse["stage1_shisu"], "odds": axis_horse["odds"]}],
            "main_2nd": [{"umaban": h["umaban"], "bamei": h["bamei"], "shisu": h["shisu"], "stage1_shisu": h["stage1_shisu"], "myoumi": h["myoumi"], "odds": h["odds"]} for h in main_2nd_horses],
            "saver_3rd": [{
                "umaban": h["umaban"], "bamei": h["bamei"], "shisu": h["shisu"],
                "stage1_shisu": h["stage1_shisu"], "stage1_rank": h["stage1_rank"], "odds": h["odds"],
                "rescued": h.get("is_bias_victim_rescued", False), "rescue_type": h.get("rescue_type", "normal"),
                "role_label": h.get("role_label", "")
            } for h in saver_3rd_horses],
            "eliminated": eliminated_details
        },
        "tansho": {"picks": tansho_list, "count": len(tansho_list)},
        "fukusho": {"picks": fukusho_list, "count": len(fukusho_list)},
        "wide": {"axis": axis_umaban, "targets": row2, "combos": wide_combos, "count": len(wide_combos)},
        "sanrenpuku_nagashi": {"axis": axis_umaban, "targets": row3, "combos": sanrenpuku_nagashi_combos, "count": len(sanrenpuku_nagashi_combos)},
        "sanrenpuku_formation": {"row1": row1, "row2": row2, "row3": row3, "combos": sanrenpuku_form_combos, "count": len(sanrenpuku_form_combos)},
        "sanrentan_nagashi": {"first": axis_umaban, "targets": row3, "combos": sanrentan_nagashi_combos, "count": len(sanrentan_nagashi_combos)},
        "sanrentan_formation": {"first": st_first, "second": st_second, "third": st_third, "combos": sanrentan_form_combos, "count": len(sanrentan_form_combos)}
    }


def build_win5_race_profile(horses_data: List[Dict[str, Any]], betting_tickets: Dict[str, Any]) -> Dict[str, Any]:
    if not horses_data:
        return {}

    by_stage2 = sorted(horses_data, key=lambda x: x["shisu"], reverse=True)
    by_stage1 = sorted(horses_data, key=lambda x: x["stage1_shisu"], reverse=True)

    axis_list = betting_tickets.get("formation_groups", {}).get("axis_1st", [])
    axis_u = axis_list[0]["umaban"] if axis_list else by_stage2[0]["umaban"]
    axis_h = next((h for h in horses_data if h["umaban"] == axis_u), by_stage2[0])
    second_h = next((h for h in by_stage2 if h["umaban"] != axis_u), by_stage2[1] if len(by_stage2) > 1 else axis_h)

    shisu_gap = round(axis_h["shisu"] - second_h["shisu"], 1)
    has_box_risk = axis_h.get("box_in_risk_level") in ["HIGH_BOX_RISK", "MOD_BOX_RISK"]

    if shisu_gap >= 3.2 and axis_h["stage1_rank"] == 1 and not has_box_risk:
        difficulty = "BANKER"
        badge_label = "👑 1強バンク候補（推奨1〜2頭）"
        rec_count = 1
    elif shisu_gap < 1.5 or has_box_risk or axis_h["stage1_rank"] >= 3:
        difficulty = "CHAOS"
        badge_label = "💣 波乱・広め推奨（推奨3〜5頭）"
        rec_count = 4
    else:
        difficulty = "STANDARD"
        badge_label = "⚡ 標準・上位決着（推奨2〜3頭）"
        rec_count = 2

    ordered_umabans: List[int] = [axis_u]
    for m in betting_tickets.get("formation_groups", {}).get("main_2nd", []):
        if m["umaban"] not in ordered_umabans:
            ordered_umabans.append(m["umaban"])

    for s1_h in by_stage1[:2]:
        if s1_h["umaban"] not in ordered_umabans:
            ordered_umabans.append(s1_h["umaban"])

    for s3 in betting_tickets.get("formation_groups", {}).get("saver_3rd", []):
        if s3["umaban"] not in ordered_umabans:
            ordered_umabans.append(s3["umaban"])

    for h in by_stage2:
        if h["umaban"] not in ordered_umabans:
            ordered_umabans.append(h["umaban"])

    candidates = []
    for rank_idx, u in enumerate(ordered_umabans[:6]):
        h_obj = next((x for x in horses_data if x["umaban"] == u), None)
        if not h_obj:
            continue
        candidates.append({
            "priority": rank_idx + 1,
            "umaban": h_obj["umaban"],
            "bamei": h_obj["bamei"],
            "shisu": h_obj["shisu"],
            "stage1_rank": h_obj["stage1_rank"],
            "myoumi": h_obj["myoumi"],
            "odds": h_obj["odds"],
            "role_label": h_obj.get("role_label", ""),
            "badges": h_obj.get("tactical_badges", [])[:2]
        })

    return {
        "difficulty": difficulty,
        "badge_label": badge_label,
        "shisu_gap": shisu_gap,
        "recommended_count": rec_count,
        "candidates": candidates
    }


@app.post("/diagnose_race")
def diagnose_race(request: RaceRequest):
    horses_data = []
    course_enc = safe_encode('course', request.course_type)
    weather_enc = safe_encode('weather', request.weather)
    cond_enc = safe_encode('condition', request.track_condition)
    place_code = request.race_id[4:6] if len(request.race_id) >= 6 else "05"
    course_key = f"{place_code}_{request.course_type}_{request.distance}"
    first_corner_type = get_first_corner_type(place_code, request.course_type, request.distance)
    use_v2_features = (int(model.num_feature()) >= 24)

    c_stats = course_history_db.get(course_key, {})
    top3_up = c_stats.get('top3_up', [])
    pace_f = c_stats.get('pace_first', [])
    pace_l = c_stats.get('pace_last', [])

    expected_standard_time = get_expected_standard_time(c_stats, request.course_type, request.distance)
    base_req_up = float(np.mean(top3_up)) if top3_up else (37.5 if request.course_type == "ダ" else 34.8)
    base_pace_f = float(np.mean(pace_f)) if pace_f else 35.0
    base_pace_l = float(np.mean(pace_l)) if pace_l else 35.0

    base_rpci = round((base_pace_f / base_pace_l) * 50.0, 1) if base_pace_l > 0 else 50.0
    base_rpci_type = get_pci_label(base_rpci)

    avg_pace_f, avg_pace_l, avg_req_up = adjust_pace_times(
        request.expected_pace, base_pace_f, base_pace_l, base_req_up
    )
    if request.course_type == "芝" and (request.track_condition in ["稍", "重", "不"] or request.cushion_value <= 8.9):
        avg_req_up += 0.8 if request.track_condition in ["重", "不"] else 0.4
    elif request.course_type == "ダ" and request.track_condition in ["稍", "重", "不"]:
        avg_req_up -= 0.4

    place_dict = {'01':'札幌', '02':'函館', '03':'福島', '04':'新潟', '05':'東京', '06':'中山', '07':'中京', '08':'京都', '09':'阪神', '10':'小倉'}
    total_horses_cnt = len(request.horses)
    avg_kinryou = float(np.mean([h.kinryou for h in request.horses])) if request.horses else 55.5

    valid_odds_h = [h for h in request.horses if h.odds > 1.0]
    odds_values_check = [float(h.odds) for h in valid_odds_h]
    odds_available = (len(odds_values_check) >= 2 and float(np.std(odds_values_check)) > 0.35)

    fav5 = sorted(valid_odds_h, key=lambda x: x.odds)[:5] if (odds_available and len(valid_odds_h) >= 5) else request.horses[:5]
    fav_closer_skew = sum(1 for h in fav5 if int(round(h.kyakushitsu)) >= 3) >= 4

    # 近走限定（直近5走・240日以内）の出場馬間・相対タイム差＆メンバー濃度評価を一括算出
    recent_rel_map = evaluate_recent_field_relative_performance(
        request.horses, None, request.course_type, request.distance
    )

    temp_items = []
    all_horses_early_info = []

    for horse in request.horses:
        bamei_clean = _normalize_horse_name_key(horse.bamei)
        h_stats = horse_history_db.get(bamei_clean, {})
        zenso, real_agari_opt, kaisuu, power_score, makuri_flag = get_horse_real_stats(bamei_clean)
        early_3f_sec = estimate_horse_early_3f_speed(bamei_clean, request.distance)
        kyaku_int = int(round(horse.kyakushitsu))

        # ハイレベル戦の僅差敗戦や実力馬は生着順のままLightGBMで不当減点されないよう補正
        last_recs_h = get_active_horse_records(bamei_clean)
        last_mg = infer_margin_seconds(last_recs_h[-1]) if last_recs_h else 1.0
        last_cf = infer_class_factor(last_recs_h[-1]) if last_recs_h else 0.85
        if last_cf >= 1.15 and last_mg <= 0.45 and zenso >= 5.0:
            effective_zenso_for_lgb = min(zenso, 4.0)
        elif power_score >= 0.77:
            effective_zenso_for_lgb = min(zenso, 5.0)
        else:
            effective_zenso_for_lgb = zenso

        all_horses_early_info.append({
            "umaban": int(horse.umaban),
            "wakuban": int(horse.wakuban),
            "kyakushitsu": kyaku_int,
            "early_3f": early_3f_sec
        })

        course_up_times = h_stats.get('course_up_times', {}).get(course_key, [])
        if course_up_times:
            valid_c_ups = [u for u in course_up_times if u < 39.0]
            course_up = float(np.mean(valid_c_ups)) if valid_c_ups else base_req_up
            real_agari_for_lgb = real_agari_opt if real_agari_opt is not None else course_up
            time_diff_base = course_up - base_req_up
            time_diff = course_up - avg_req_up
        elif real_agari_opt is not None:
            course_up = real_agari_opt
            real_agari_for_lgb = real_agari_opt
            time_diff_base = course_up - base_req_up
            time_diff = course_up - avg_req_up
        else:
            course_up = base_req_up
            real_agari_for_lgb = base_req_up
            time_diff_base = 0.0
            time_diff = 0.0

        # 逃げ馬は自らペースを作るため上りが遅くなりやすく、LightGBM入力時の上り差減点を緩和
        if kyaku_int == 1 and time_diff > 0.2:
            time_diff_lgb = 0.15
            real_agari_for_lgb = avg_req_up + 0.15
        else:
            time_diff_lgb = time_diff

        kishu_enc = safe_encode('kishu', horse.kishu)

        time_limit_mult = get_time_limit_multiplier(
            bamei_clean, request.course_type, request.distance,
            expected_standard_time, request.cushion_value, request.track_condition
        )
        s1_ped_mult, s2_ped_mult, ped_label, dist_badges = evaluate_pedigree_and_distance_aptitude(
            bamei_clean, request.course_type, request.distance, request.track_condition, request.cushion_value, request.expected_pace
        )
        overseas_s1_mult, overseas_s2_mult, overseas_badges, is_foreign_trained = evaluate_overseas_g1_aptitude(bamei_clean)
        s1_ped_mult = float(np.clip(s1_ped_mult * overseas_s1_mult, 0.90, 1.12))
        s2_ped_mult = float(np.clip(s2_ped_mult * overseas_s2_mult, 0.88, 1.16))

        course_turn_mult, course_badges = evaluate_course_turn_and_slope_aptitude(
            bamei_clean, place_code, request.course_type, request.distance
        )
        rebound_mult, rebound_badges = evaluate_rebound_and_class_transition(
            bamei_clean, request.distance, horse.odds,
            target_track_cond=request.track_condition, cushion_val=request.cushion_value,
            expected_pace=request.expected_pace
        )
        physique_mult, physique_badges = evaluate_physique_and_load_balance(
            bamei_clean, horse.bataijuu, horse.kinryou, horse.condition_override,
            request.course_type, request.track_condition, request.cushion_value, place_code
        )

        # 海外戦起因の誤爆（6着以下海外戦での僅差扱い・欧州斤量差）を除去
        last_is_ov = bool(last_recs_h and str(last_recs_h[-1].get("course", "")).startswith("99_"))
        if last_is_ov:
            physique_badges = [b for b in physique_badges if "前走比斤量減" not in b]
            if physique_mult > 1.0:
                physique_mult = 1.000
            if zenso >= 6.0:
                rebound_badges = [b for b in rebound_badges if "前走重賞僅差" not in b]
                if rebound_mult > 1.015:
                    rebound_mult = 1.010

        if is_foreign_trained and physique_mult < 1.0:
            physique_mult = max(physique_mult, 0.995)
            physique_badges = [b for b in physique_badges if "小柄" not in b]

        rel_info = recent_rel_map.get(horse.bamei) or recent_rel_map.get(bamei_clean) or {"mult": 1.000, "badge": ""}
        matchup_mult = float(rel_info.get("mult", 1.000))
        matchup_label = str(rel_info.get("badge", ""))
        s1_rel_mult = float(np.clip(1.0 + (matchup_mult - 1.0) * 0.70, 0.960, 1.045))

        rot_mult = float(horse.rotation_mult) if horse.rotation_mult else 1.00
        rot_label = str(horse.rotation_label or "")
        if rot_mult == 1.00 and not rot_label:
            rot_mult, rot_label = evaluate_rotation_aptitude(bamei_clean, None, power_score, request.distance)

        gear_mult, gear_label = evaluate_lap_gear_aptitude(
            bamei_clean, request.course_type, request.distance,
            request.cushion_value, request.track_condition, request.expected_pace,
            req_up_sec=avg_req_up, power_score=power_score, makuri_flag=makuri_flag
        )
        jockey_mult, jockey_label = evaluate_jockey_stage_synergy(
            horse.kishu, int(horse.wakuban), kyaku_int,
            request.distance, request.cushion_value, makuri_flag, track_cond=request.track_condition
        )

        t_rank = str(horse.training_rank or "B").upper()
        training_mult = TRAINING_RANK_MULTIPLIERS.get(t_rank, 1.00)

        b_feats = extract_b_option_lgb_features(bamei_clean, request.distance) if use_v2_features else {}

        stage1_row = {
            '枠番': 4.0, '馬番': 8.0, '斤量': horse.kinryou, '馬体重_数値': 480.0,
            'distance': request.distance, 'course_type_enc': course_enc, 'weather_enc': weather_enc,
            'track_condition_enc': cond_enc, '舞台_平均前半ペース': base_pace_f, '舞台_平均後半ペース': base_pace_l,
            '舞台_平均要求上がり': base_req_up, '過去基本脚質': horse.kyakushitsu, '前走着順': effective_zenso_for_lgb,
            '近3走_平均上がり': real_agari_for_lgb, '同舞台_平均上がり': course_up, '出走回数': kaisuu,
            '上がりタイム差分': time_diff_base if kyaku_int >= 2 else min(time_diff_base, 0.15), 'kishu_enc': kishu_enc
        }
        if use_v2_features:
            stage1_row.update(b_feats)
        stage1_input = pd.DataFrame([stage1_row])
        raw_pred_stage1 = float(model.predict(stage1_input)[0])
        stage1_prob = calculate_stage1_pure_score(
            raw_pred_stage1, horse, power_score, time_diff_base, s1_ped_mult,
            odds_available=odds_available, recent_rel_mult=s1_rel_mult
        )

        stage2_row = {
            '枠番': horse.wakuban, '馬番': horse.umaban, '斤量': horse.kinryou, '馬体重_数値': horse.bataijuu,
            'distance': request.distance, 'course_type_enc': course_enc, 'weather_enc': weather_enc,
            'track_condition_enc': cond_enc, '舞台_平均前半ペース': avg_pace_f, '舞台_平均後半ペース': avg_pace_l,
            '舞台_平均要求上がり': avg_req_up, '過去基本脚質': horse.kyakushitsu, '前走着順': effective_zenso_for_lgb,
            '近3走_平均上がり': real_agari_for_lgb, '同舞台_平均上がり': course_up, '出走回数': kaisuu,
            '上がりタイム差分': time_diff_lgb, 'kishu_enc': kishu_enc
        }
        if use_v2_features:
            stage2_row.update(b_feats)
        input_data = pd.DataFrame([stage2_row])
        raw_pred = float(model.predict(input_data)[0])
        h_pci, h_pci_type = get_horse_pci_stats(bamei_clean)

        temp_items.append({
            "horse": horse, "bamei_clean": bamei_clean, "raw_pred": raw_pred, "stage1_prob": stage1_prob,
            "power_score": power_score, "makuri_flag": makuri_flag, "early_3f_sec": early_3f_sec,
            "h_pci": h_pci, "h_pci_type": h_pci_type, "time_diff": time_diff,
            "time_limit_mult": time_limit_mult, "s2_ped_mult": s2_ped_mult, "ped_label": ped_label,
            "overseas_badges": overseas_badges, "is_foreign_trained": is_foreign_trained,
            "dist_badges": dist_badges, "course_turn_mult": course_turn_mult, "course_badges": course_badges,
            "rebound_mult": rebound_mult, "rebound_badges": rebound_badges,
            "physique_mult": physique_mult, "physique_badges": physique_badges,
            "matchup_mult": matchup_mult, "matchup_label": matchup_label,
            "rot_mult": rot_mult, "rot_label": rot_label, "gear_mult": gear_mult, "gear_label": gear_label,
            "jockey_mult": jockey_mult, "jockey_label": jockey_label, "t_rank": t_rank, "training_mult": training_mult
        })

    s1_probs = [item["stage1_prob"] for item in temp_items]
    s1_mean = np.mean(s1_probs) if s1_probs else 0
    s1_std = np.std(s1_probs) if s1_probs else 1
    for item in temp_items:
        s1_val = ((item["stage1_prob"] - s1_mean) / s1_std) * 10 + 50 if s1_std > 0 else 50.0
        item["stage1_shisu"] = round(float(s1_val), 1)

    by_s1 = sorted(temp_items, key=lambda x: x["stage1_shisu"], reverse=True)
    for idx, item in enumerate(by_s1):
        item["stage1_rank"] = idx + 1

    stage1_gap_to_2nd = round(by_s1[0]["stage1_shisu"] - by_s1[1]["stage1_shisu"], 1) if len(by_s1) >= 2 else 0.0

    for item in temp_items:
        horse = item["horse"]
        tactical_mult, tactical_badges, box_risk_level = evaluate_box_in_and_lead_risk(
            horse.wakuban, horse.umaban, horse.kyakushitsu, horse.odds, horse.kinryou,
            item["stage1_rank"], stage1_gap_to_2nd, total_horses_cnt, all_horses_early_info,
            request.course_type, request.distance, request.cushion_value,
            track_cond=request.track_condition, fav_closer_skew=fav_closer_skew,
            first_corner_type=first_corner_type, avg_kinryou=avg_kinryou
        )
        if item["is_foreign_trained"] and box_risk_level in ["HIGH_BOX_RISK", "MOD_BOX_RISK"]:
            tactical_mult = max(tactical_mult, 0.990)

        final_score, bias_mult, pace_mult, cond_mult = calculate_comprehensive_score(
            item["raw_pred"], horse, item["power_score"], item["makuri_flag"],
            item["h_pci"], item["h_pci_type"], item["time_diff"],
            request.expected_pace, request.track_bias, request.bias_strength, request.cushion_value,
            base_rpci, item["time_limit_mult"], item["s2_ped_mult"],
            item["rot_mult"], item["training_mult"],
            stage1_rank=item["stage1_rank"], total_horses=total_horses_cnt,
            track_condition=request.track_condition, course_type=request.course_type,
            tactical_mult=tactical_mult, gear_mult=item["gear_mult"],
            jockey_mult=item["jockey_mult"], course_turn_mult=item["course_turn_mult"],
            rebound_mult=item["rebound_mult"], physique_mult=item["physique_mult"],
            matchup_mult=item["matchup_mult"],
            distance=request.distance, odds_available=odds_available, avg_kinryou=avg_kinryou
        )

        all_badges: List[str] = list(item["overseas_badges"]) + list(tactical_badges)
        matchup_list = [item["matchup_label"]] if item["matchup_label"] else []
        for b_extra in (matchup_list + item["dist_badges"] + item["course_badges"] + item["rebound_badges"] + item["physique_badges"]):
            if b_extra and b_extra not in all_badges:
                all_badges.append(b_extra)
        if item["gear_label"]:
            all_badges.append(item["gear_label"])
        if item["jockey_label"]:
            all_badges.append(item["jockey_label"])
        if "☔" in item["ped_label"] and not any("☔" in b for b in all_badges):
            all_badges.append("☔芝道悪血統◎")
        if "🌊" in item["ped_label"] and not any("🌊" in b for b in all_badges):
            all_badges.append("🌊湿ダート血統◎")

        display_rot_label = (f"{' '.join(tactical_badges)} / {item['rot_label']}" if item["rot_label"] else " ".join(tactical_badges)) if tactical_badges else item["rot_label"]
        extra_tags = [x for x in [item["gear_label"], item["jockey_label"]] if x]
        display_ped_label = (f"{item['ped_label']} [{' / '.join(extra_tags)}]" if item["ped_label"] else " / ".join(extra_tags)) if extra_tags else item["ped_label"]

        history_details = build_horse_history_details(item["bamei_clean"], place_dict)

        horses_data.append({
            "wakuban": int(horse.wakuban),
            "umaban": int(horse.umaban), "bamei": item["bamei_clean"], "odds": float(horse.odds),
            "stage1_prob": item["stage1_prob"], "stage1_shisu": item["stage1_shisu"], "stage1_rank": item["stage1_rank"],
            "base_prob": final_score, "time_diff": round(item["time_diff"], 2),
            "pci": item["h_pci"], "pci_type": item["h_pci_type"], "early_3f_sec": item["early_3f_sec"],
            "bataijuu": horse.bataijuu, "weight_change": horse.weight_change,
            "training_rank": item["t_rank"], "rotation_label": display_rot_label, "pedigree_label": display_ped_label,
            "tactical_badges": all_badges, "box_in_risk_level": box_risk_level, "lap_gear_label": item["gear_label"],
            "time_limit_mult": round(item["time_limit_mult"], 2),
            "bias_mult": bias_mult, "pace_mult": pace_mult, "condition_mult": cond_mult, "tactical_mult": tactical_mult,
            "power_score": round(item["power_score"], 2), "history_details": history_details
        })

    probs = [h["base_prob"] for h in horses_data]
    mean_prob = np.mean(probs) if probs else 0
    std_prob = np.std(probs) if probs else 1

    for h in horses_data:
        shisu = ((h["base_prob"] - mean_prob) / std_prob) * 10 + 50 if std_prob > 0 else 50.0
        h["shisu"] = round(float(shisu), 1)
        h["shisu_diff"] = round(h["shisu"] - h["stage1_shisu"], 1)

    exp_scores = [math.exp((h["shisu"] - 50.0) / 6.5) for h in horses_data]
    sum_exp = sum(exp_scores) if sum(exp_scores) > 0 else 1.0
    for h, exp_s in zip(horses_data, exp_scores):
        h["norm_win_prob"] = round(float(exp_s / sum_exp), 4)

    myoumi_values = []
    for h in horses_data:
        if h["odds"] > 0 and odds_available:
            effective_odds = math.pow(min(float(h["odds"]), 25.0), 0.38)
            ability_gate = 1.0 / (1.0 + math.exp(-(h["shisu"] - 52.0) / 2.5))
            s1_diff = float(h["stage1_shisu"]) - 50.0
            jiriki_factor = float(np.clip(1.0 + (s1_diff * 0.015), 0.78, 1.12))
            longshot_penalty = 0.72 if (float(h["odds"]) >= 35.0 and float(h["stage1_shisu"]) < 54.0) else 1.0
            ev = h["norm_win_prob"] * effective_odds * ability_gate * jiriki_factor * longshot_penalty
            h["raw_ev"] = ev
            myoumi_values.append(ev)
        else:
            h["raw_ev"] = 0.0

    if myoumi_values:
        m_mean = np.mean(myoumi_values)
        m_std = np.std(myoumi_values)
        for h in horses_data:
            if h["odds"] > 0 and odds_available:
                m_shisu = ((h["raw_ev"] - m_mean) / m_std) * 10 + 50 if m_std > 0 else 50.0
                h["myoumi"] = round(float(m_shisu), 1)
            else:
                h["myoumi"] = 50.0
    else:
        for h in horses_data:
            h["myoumi"] = 50.0

    horses_data.sort(key=lambda x: x["shisu"], reverse=True)
    for idx, h in enumerate(horses_data):
        h["stage2_rank"] = idx + 1

    betting_tickets = build_betting_recommendations(horses_data)
    win5_profile = build_win5_race_profile(horses_data, betting_tickets)

    return {
        "status": "success",
        "diagnosis": horses_data,
        "betting_tickets": betting_tickets,
        "win5_profile": win5_profile,
        "req_up": round(avg_req_up, 2),
        "pace_f": round(avg_pace_f, 1),
        "pace_l": round(avg_pace_l, 1),
        "rpci": base_rpci,
        "rpci_type": base_rpci_type
    }


@app.post("/simulate_race")
def simulate_race(request: RaceRequest):
    diag_res = diagnose_race(request)
    diagnosed = diag_res.get("diagnosis", [])

    sim_scores = []
    for h in diagnosed:
        target_index = (h["shisu"] * 0.85) + (h.get("myoumi", 50.0) * 0.15)
        noise = np.random.normal(0, 3.2)
        sim_scores.append({
            "umaban": h["umaban"],
            "bamei": h["bamei"],
            "shisu": h["shisu"],
            "time_diff": h["time_diff"],
            "score": target_index + noise
        })

    sim_scores.sort(key=lambda x: x["score"], reverse=True)
    results = [
        {
            "umaban": sim["umaban"],
            "bamei": sim["bamei"],
            "shisu": sim["shisu"],
            "time_diff": sim["time_diff"],
            "rank": i + 1
        }
        for i, sim in enumerate(sim_scores)
    ]

    return {
        "status": "success",
        "ranking": results,
        "req_up": diag_res.get("req_up", 35.0),
        "pace_f": diag_res.get("pace_f", 35.0),
        "pace_l": diag_res.get("pace_l", 35.0)
    }
# ====== ここまで main.py [Part 3/3 (最終行)] ======
