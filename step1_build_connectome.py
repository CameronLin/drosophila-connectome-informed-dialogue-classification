#!/usr/bin/env python3
"""Step 1:原始連接圖 → edges.parquet(全腦有向邊)與神經元正負號表。

需要約 2 GB 記憶體上限、約 17 GiB 暫存空間;產物放在 FLYCALL_WORK/derived。
"""

from __future__ import annotations

import time

from flycall import connectome
from flycall.config import DERIVED, RAW, read_json, require, sha256_file, write_json
from flycall.sources import NEUROTRANSMITTERS, WEIGHTS


def main() -> int:
    # 計時用
    started = time.perf_counter()
    # 先確認兩個原始檔存在,且 SHA-256 正確
    for spec in (WEIGHTS, NEUROTRANSMITTERS):
        path = require(RAW / spec["name"], "step0_download.py")
        if sha256_file(path) != spec["sha256"]:
            raise SystemExit(f"{path} 的 SHA-256 不符。")
    DERIVED.mkdir(parents=True, exist_ok=True)
    # summary.json:記錄這一步的產物雜湊與統計,下次執行時用來判斷能否跳過
    summary_path = DERIVED / "summary.json"

    edges_path = DERIVED / "edges.parquet"
    # 若 edges.parquet 已存在,且雜湊與上次記錄一致 → 跳過最耗時的匯入(約 1.5 億列)
    previous = read_json(summary_path) if summary_path.exists() else {}
    if edges_path.exists() and previous.get("edges", {}).get("edges_sha256") == sha256_file(edges_path):
        print("edges.parquet 已存在且與上次紀錄一致,跳過匯入。")
        edges = previous["edges"]
    else:
        edges = connectome.build_edges(RAW / WEIGHTS["name"], DERIVED)
    # 正負號表很小,每次都重新建立
    signs = connectome.build_signs(RAW / NEUROTRANSMITTERS["name"], DERIVED)
    # 寫入摘要並印出統計
    write_json(summary_path, {"edges": edges, "signs": signs})
    print(f"邊數 {edges['edge_count']:,};興奮 {signs['excitatory']:,}、抑制 {signs['inhibitory']:,}、"
          f"未指定 {signs['unsigned']:,} 個神經元")
    print(f"完成,{time.perf_counter() - started:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
