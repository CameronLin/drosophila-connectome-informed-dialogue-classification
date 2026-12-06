"""路徑與共用工具。所有路徑都相對於本資料夾,整個資料夾可以直接搬移。

兩個環境變數可以改位置:
  FLYCALL_WORK     大型檔案(連接圖原始檔、Parquet、E5 模型),預設放在資料夾外
  FLYCALL_RESULTS  執行結果,預設 <本資料夾>/results
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

# 專案根目錄:本檔在 flycall/ 底下,parents[1] 就是上一層
ROOT = Path(__file__).resolve().parents[1]
# 資料集資料夾;REFERENCE 是報告採用的原始結果,verify.py 用它來比對重跑結果
DATA = ROOT / "data" / "dataset_v2"
REFERENCE = ROOT / "reference" / "report_results.json"


# 大型檔案的預設位置:Windows 用 %LOCALAPPDATA%,否則用 ~/.cache。
# 刻意放在專案資料夾外,避免被 OneDrive 之類的雲端同步。
def _default_work() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "FlyCall-1999-G1G2" if base else Path.home() / ".cache" / "flycall-1999-g1g2"


# 環境變數優先,沒設定才用預設值;resolve() 轉成絕對路徑
WORK = Path(os.environ.get("FLYCALL_WORK") or _default_work()).resolve()
RESULTS = Path(os.environ.get("FLYCALL_RESULTS") or ROOT / "results").resolve()

# 各階段的資料夾位置(大型檔案在 WORK 底下,結果在 RESULTS 底下)
RAW = WORK / "raw"  # step0 下載的 MaleCNS 原始檔
DERIVED = WORK / "derived"  # step1 產生的 edges / 正負號表
# E5 模型在 Hugging Face 的 commit 雜湊:釘死版本,結果才能重現
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_SNAPSHOT = WORK / "e5" / E5_REVISION

# step2 / step3 / step4 的輸出位置
SUBGRAPH_DIR = RESULTS / "subgraph"
EMBEDDINGS = RESULTS / "embeddings" / "train_validation.npz"
BASELINE_DIR = RESULTS / "baselines"

# G1 = 所有神經元都是興奮(+1);G2 = 依神經傳導物質有興奮 / 抑制
# T_VALUES = 訊號在圖上傳遞的步數 T(= 最多走幾跳)
GRAPHS = ("G1", "G2")
T_VALUES = (2, 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        # 每次讀 8 MB,分段更新雜湊;大檔案也不會吃光記憶體
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """與資料格式無關的內容雜湊(不受換行符號影響)。"""

    # sort_keys + 固定分隔符號:同樣的內容一定產生同樣的字串,雜湊才穩定
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def new_output_dir(path: Path) -> Path:
    """結果資料夾不覆寫;要重跑請先自行刪除或改用 FLYCALL_RESULTS。"""

    # 資料夾已有內容就中止,避免覆寫既有結果
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} 已有內容,不覆寫。請先移除,或把 FLYCALL_RESULTS 指到新資料夾。")
    path.mkdir(parents=True, exist_ok=True)
    return path


def require(path: Path, step: str) -> Path:
    # 前一步的產物不存在 → 提示該先執行哪一步
    if not path.exists():
        raise SystemExit(f"缺少 {path},請先執行 {step}。")
    return path
