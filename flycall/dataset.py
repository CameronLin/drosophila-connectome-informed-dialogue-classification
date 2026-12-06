"""凍結資料集 v2.0.0 的讀取與檢查。"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .config import DATA, sha256_file
from .metrics import LABEL_ORDER

# 資料集版本;FILES 是凍結檔案清單:{用途: (檔名, 預期 SHA-256)}
VERSION = "v2.0.0"
FILES = {
    "jsonl": ("formal_dataset_v2.0.0.jsonl", "2217855d7d874b794063027b53abf79399dff184117f2ae8942bf52e6489c470"),
    "csv": ("formal_dataset_v2.0.0.csv", "10c8826b49f115a9a82995e96f91eff46652a7c89eadf7c854c147f99cca16ec"),
    "taxonomy": ("taxonomy_v1.3_dataset_v2.yaml", "fbbbb7a945ecd0bebe23f7bfddc0e16f8b4c70fdfe21edb4acdf6772531db96c"),
    "manifest": ("formal_split_manifest_frozen_v1.0.yaml", "d60f97f9948da568fbdf9ff00953f088ddbc117ce99ed64ebc10a00b4cad87fb"),
}
# 預期的切分筆數:train 700 / validation 150 / test 150
SPLIT_COUNTS = {"train": 700, "validation": 150, "test": 150}


def source_sha256() -> dict[str, str]:
    """檢查四個凍結檔案沒有被改過,回傳雜湊。"""

    result = {}
    for key, (name, expected) in FILES.items():
        # 重新計算雜湊,與凍結值比對;不同就代表檔案被改過(或換行符號被轉換)
        actual = sha256_file(DATA / name)
        if actual != expected:
            raise SystemExit(f"{name} 的 SHA-256 與凍結版本不同(可能被修改,或換行符號被轉換)。")
        result[key] = actual
    return result


def load_records() -> list[dict[str, Any]]:
    """依 JSONL 原順序回傳 1,000 筆,並檢查切分與情境家族隔離。"""

    source_sha256()
    # JSONL:一行一筆通話,逐行解析
    text = (DATA / FILES["jsonl"][0]).read_text(encoding="utf-8")
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    # 檢查 1:各 split 筆數
    if dict(Counter(row["split"] for row in records)) != SPLIT_COUNTS:
        raise SystemExit("split 筆數不是 700 / 150 / 150。")
    # 檢查 2:五個類別各 200 筆
    if Counter(row["label_id"] for row in records) != Counter({label: 200 for label in LABEL_ORDER}):
        raise SystemExit("每一類必須是 200 筆。")
    # 檢查 3:同一個情境家族(scenario_family_id)只能出現在同一個 split,
    # 否則相似的通話會同時出現在訓練與測試,造成資料洩漏
    family_splits: dict[str, set[str]] = {}
    for row in records:
        family_splits.setdefault(row["scenario_family_id"], set()).add(row["split"])
    if any(len(splits) != 1 for splits in family_splits.values()):
        raise SystemExit("有情境家族跨越多個 split。")
    return records


def rows_of(records: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [row for row in records if row["split"] == split]
