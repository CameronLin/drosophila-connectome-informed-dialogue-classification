"""MaleCNS 原始檔 → 邊表(edges.parquet)與神經元正負號表。"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from .config import sha256_file, sha256_json

# 原始權重檔的列數(固定值,用來檢查有沒有讀漏)
SOURCE_ROW_COUNT = 151_856_684
# 每次寫入 DuckDB 的列數
READ_BATCH_ROWS = 65_536
# 原始檔欄位:突觸前神經元 ID、突觸後神經元 ID、權重(突觸數)
SOURCE_SCHEMA = pa.schema([("body_pre", pa.int64()), ("body_post", pa.int64()), ("weight", pa.int64())])

# 正負號規則:ACh +1;GABA、組織胺 −1;麩胺酸 −1(G2);
# 多巴胺 / 章魚胺 / 血清素、unclear 與缺值不指定(0)。
# 快速傳導物質對應的正負號:乙醯膽鹼 → 興奮;GABA、組織胺 → 抑制
FAST_SIGNS = {"acetylcholine": 1, "gaba": -1, "histamine": -1}
# 麩胺酸另外設定(依專案規則為 −1 抑制),方便單獨調整
GLUTAMATE_SIGN = -1
# 調節型傳導物質:不指定正負號
MODULATORY = frozenset({"dopamine", "octopamine", "serotonin"})


def build_edges(weights_path: Path, output_dir: Path) -> dict[str, Any]:
    """把相同 (source, target) 的權重加總,依 (source, target) 排序寫成 Parquet。"""

    # 流程:DuckDB 分批讀入 → 相同 (source, target) 的權重加總 → 排序後寫成 Parquet。
    # 先寫到 staging 暫存資料夾,全部驗證通過才搬到正式位置。
    edges_path = output_dir / "edges.parquet"
    staging = output_dir / "edges-staging"
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "spill").mkdir(parents=True)
    # 確認暫存磁碟空間足夠(約 17 GiB)
    if shutil.disk_usage(staging).free < SOURCE_ROW_COUNT * 112 + (1 << 30):
        raise SystemExit("匯入需要約 17 GiB 的暫存磁碟空間,目前不足。")

    # 把路徑包成 SQL 字串(單引號要加倍跳脫)
    def quoted(path: Path) -> str:
        return "'" + str(path).replace("'", "''") + "'"

    # 使用磁碟型 DuckDB 處理約 1.5 億列。
    # 限制記憶體與執行緒數;超出記憶體的資料會溢出(spill)到暫存資料夾。
    connection = duckdb.connect(str(staging / "aggregation.duckdb"))
    try:
        # 不需要保留輸入順序,可以讓 DuckDB 更省記憶體;接著建立暫存的輸入表
        connection.execute("SET memory_limit='2GB'")
        connection.execute(f"SET temp_directory={quoted(staging / 'spill')}")
        connection.execute("SET threads=2")
        connection.execute("SET preserve_insertion_order=false")
        connection.execute(
            "CREATE TABLE normalized_input (source_id BIGINT NOT NULL, target_id BIGINT NOT NULL, weight BIGINT NOT NULL)"
        )
        # 用 Arrow IPC(.feather)分批讀取,不必一次載入整個檔案;欄位必須和預期一致
        reader = ipc.open_file(weights_path)
        if reader.schema != SOURCE_SCHEMA:
            raise SystemExit(f"原始檔欄位不符:{reader.schema}")
        # 累計讀入的列數與權重總和,最後用來核對加總前後沒有遺失資料
        input_rows, input_weight = 0, 0
        for index in range(reader.num_record_batches):
            batch = reader.get_batch(index)
            # 資料品質檢查:不可有缺值,權重必須為正數
            if any(column.null_count for column in batch.columns) or pc.any(pc.less_equal(batch.column(2), 0)).as_py():
                raise SystemExit(f"原始檔第 {index} 批含缺值或非正權重。")
            # 每個 batch 再切成小塊寫入 DuckDB,控制記憶體用量
            for offset in range(0, batch.num_rows, READ_BATCH_ROWS):
                piece = batch.slice(offset, READ_BATCH_ROWS)
                table = pa.Table.from_arrays(piece.columns, names=["source_id", "target_id", "weight"])
                # 把 Arrow 表暫時註冊成 DuckDB 的檢視表 _batch,INSERT 完就移除
                connection.register("_batch", table)
                connection.execute("INSERT INTO normalized_input SELECT source_id, target_id, weight FROM _batch")
                connection.unregister("_batch")
                input_rows += piece.num_rows
                input_weight += int(pc.sum(piece.column(2)).as_py() or 0)
            # 每 200 批印一次進度
            if index % 200 == 0:
                print(f"  讀取 {input_rows:,} / {SOURCE_ROW_COUNT:,} 列", flush=True)
        # 讀到的總列數必須等於固定值
        if input_rows != SOURCE_ROW_COUNT:
            raise SystemExit(f"原始列數 {input_rows} 與固定值 {SOURCE_ROW_COUNT} 不符。")

        # 同一對 (source, target) 可能有多筆資料,把權重加總成一條邊
        print("  依 (source, target) 加總並排序 ...", flush=True)
        connection.execute(
            "CREATE TABLE edges AS SELECT source_id, target_id, SUM(weight) AS weight "
            "FROM normalized_input GROUP BY source_id, target_id"
        )
        # 驗證:加總後的權重總和必須等於加總前
        edge_count, output_weight = connection.execute("SELECT COUNT(*), SUM(weight) FROM edges").fetchone()
        if int(output_weight) != input_weight:
            raise SystemExit("加總後的權重總和與原始資料不一致。")
        # 依 (source, target) 排序,輸出成 ZSTD 壓縮的 Parquet
        staged = staging / "edges.parquet"
        connection.execute(
            "COPY (SELECT source_id::BIGINT AS source_id, target_id::BIGINT AS target_id, weight::BIGINT AS weight "
            f"FROM edges ORDER BY source_id, target_id) TO {quoted(staged)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 65536)"
        )
        # 驗證輸出的列數與邊數一致
        if pq.ParquetFile(staged).metadata.num_rows != edge_count:
            raise SystemExit("輸出邊數不符。")
    # 不論成功或失敗,都要關閉資料庫連線
    finally:
        connection.close()
    # 驗證通過 → 搬到正式位置並清掉暫存資料夾
    staged.replace(edges_path)
    shutil.rmtree(staging, ignore_errors=True)
    return {
        "source_rows": input_rows,
        "edge_count": edge_count,
        "weight_sum": input_weight,
        "edges_sha256": sha256_file(edges_path),
    }


def sign_for(label: str | None) -> int:
    # 沒有標籤、unclear、調節型傳導物質 → 0(不指定正負號;step2 挑子圖時會跳過這些神經元)
    if label is None or label == "unclear" or label in MODULATORY:
        return 0
    # 麩胺酸:依專案規則設為 −1(抑制)
    if label == "glutamate":
        return GLUTAMATE_SIGN
    # 遇到沒預期的標籤就中止,避免默默出錯
    if label not in FAST_SIGNS:
        raise SystemExit(f"未預期的 consensus_nt:{label!r}")
    return FAST_SIGNS[label]


def build_signs(neurotransmitter_path: Path, output_dir: Path) -> dict[str, Any]:
    """依官方 consensus_nt 欄位指定每個神經元的正負號(不另設信心門檻)。"""

    # 讀取神經傳導物質表(每個神經元一列,含官方的 consensus_nt 預測)
    source = feather.read_table(neurotransmitter_path)
    bodies = source["body"].to_pylist()
    # body ID 不可重複
    if len(set(bodies)) != len(bodies):
        raise SystemExit("body ID 重複。")
    # 每個神經元的正負號:+1 興奮、−1 抑制、0 未指定
    signs = [sign_for(label) for label in source["consensus_nt"].to_pylist()]
    # 輸出表:神經元 ID、傳導物質、細胞類型、正負號
    table = pa.table({
        "body": source["body"],
        "consensus_nt": source["consensus_nt"],
        "cell_type": source["cell_type"],
        "sign": pa.array(signs, type=pa.int8()),
    })
    pq.write_table(table, output_dir / "neuron_signs.parquet")
    # 統計各種正負號的神經元數,寫進摘要
    counts = Counter(signs)
    return {
        "neurons": len(signs),
        "excitatory": counts[1],
        "inhibitory": counts[-1],
        "unsigned": counts[0],
        # 內容雜湊:verify 時可確認正負號表與原始結果一致
        "sign_content_sha256": sha256_json({"body": bodies, "sign": signs}),
    }
