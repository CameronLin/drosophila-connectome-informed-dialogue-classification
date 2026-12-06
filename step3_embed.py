#!/usr/bin/env python3
"""Step 3:用固定版本的 E5 把 train 700 + validation 150 筆逐字稿轉成 384 維向量。

test 逐字稿在這一步不編碼;只有 step7 會處理。
"""

from __future__ import annotations

import numpy as np

from flycall import e5
from flycall.config import EMBEDDINGS, new_output_dir, write_json
from flycall.dataset import load_records, rows_of


def main() -> int:
    # 讀取資料集(同時檢查雜湊、切分筆數、類別數、情境家族隔離)
    records = load_records()
    # 只取 train + validation 共 850 筆;test 不編碼
    rows = rows_of(records, "train") + rows_of(records, "validation")
    # 輸出資料夾不覆寫
    new_output_dir(EMBEDDINGS.parent)
    print(f"編碼 {len(rows)} 筆(CPU,約數分鐘)...", flush=True)
    # 用 E5 編碼逐字稿(384 維),再以雙精度重新 L2 正規化
    vectors = e5.renormalize(e5.encode([row["transcript"] for row in rows]))
    # 與向量同順序的通話 ID,之後依 ID 對回向量
    record_ids = [row["id"] for row in rows]
    # 存成壓縮的 .npz:record_ids + vectors
    np.savez_compressed(EMBEDDINGS, record_ids=np.asarray(record_ids), vectors=vectors)
    # 整體指紋:verify.py 用它確認向量與報告的原始結果一致
    digest = e5.embeddings_digest(record_ids, vectors)
    write_json(EMBEDDINGS.parent / "summary.json", {
        "model_id": e5.MODEL_ID, "revision": e5.E5_REVISION, "prefix": e5.PREFIX,
        "records": len(rows), "test_records": 0, "embeddings_digest": digest,
    })
    print(f"寫入 {EMBEDDINGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
