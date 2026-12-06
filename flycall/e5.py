"""固定版本的 multilingual-e5-small(CPU、不微調),以及嵌入結果的存取。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import E5_REVISION, E5_SNAPSHOT, EMBEDDINGS, require, sha256_file, sha256_json
from .dataset import load_records, rows_of

# 使用的句向量模型:multilingual-e5-small(支援中文,384 維)
MODEL_ID = "intfloat/multilingual-e5-small"
# E5 規定輸入文字要加前綴;這裡一律使用 query:
PREFIX = "query: "
# 最長 512 個 token,超過的部分會被截斷
MAX_SEQ_LENGTH = 512
# 輸出向量維度
DIMENSION = 384
# 模型檔案與預期的 SHA-256;載入前逐一檢查,確保是固定版本
MODEL_FILES = {
    "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
}


def verify_snapshot(snapshot: Path = E5_SNAPSHOT) -> None:
    # 任何檔案缺少或雜湊不符都中止,並提示先執行 step0
    for name, expected in MODEL_FILES.items():
        path = snapshot / name
        if not path.is_file() or sha256_file(path) != expected:
            raise SystemExit(f"E5 檔案缺少或與固定版本({E5_REVISION})不同:{path}\n請先執行 step0_download.py。")


def encode(texts: list[str]) -> list[list[float]]:
    """逐筆(batch 1、單執行緒)編碼;自動加上 'query: ' 前綴。"""

    verify_snapshot()
    # 延遲匯入:只有真的要編碼時才載入這個很大的套件
    from sentence_transformers import SentenceTransformer

    # 單執行緒 + 一次一筆(batch 1):避免批次大小或平行運算造成浮點誤差,結果才能逐位元重現
    torch.set_num_threads(1)
    # 只讀本機的固定版本,不連網、不執行遠端程式碼
    model = SentenceTransformer(str(E5_SNAPSHOT), device="cpu", trust_remote_code=False, local_files_only=True)
    model.max_seq_length = MAX_SEQ_LENGTH
    model.eval()
    # 每段逐字稿前面加上 query: 再編碼;模型輸出已經做過 L2 正規化
    encoded = model.encode([PREFIX + text for text in texts], batch_size=1, show_progress_bar=False,
                           convert_to_numpy=True, normalize_embeddings=False)
    # 檢查輸出形狀:(筆數, 384)
    if encoded.shape != (len(texts), DIMENSION):
        raise SystemExit(f"E5 輸出形狀錯誤:{encoded.shape}")
    # 檢查每個向量的長度(L2 norm)約等於 1
    if not np.allclose(np.linalg.norm(encoded, axis=1), 1.0, atol=1e-4):
        raise SystemExit("E5 輸出向量沒有正規化。")
    return [[float(value) for value in row] for row in encoded]


def renormalize(vectors: list[list[float]]) -> np.ndarray:
    """以雙精度再做一次 L2 正規化(train / validation 的處理方式;step7 的 test 向量不做)。"""

    # 逐筆除以自己的長度 → 長度 = 1 的單位向量(雙精度)
    result = []
    for vector in vectors:
        norm = math.sqrt(sum(value * value for value in vector))
        result.append([value / norm for value in vector])
    return np.asarray(result, dtype=np.float64)


def embeddings_digest(record_ids: list[str], vectors: np.ndarray) -> str:
    # 每筆向量先各自雜湊,再依 record_id 排序後合併雜湊 → 與資料順序無關的整體指紋
    pairs = sorted((record_id, sha256_json([float(v) for v in vector])) for record_id, vector in zip(record_ids, vectors))
    return sha256_json(pairs)


@dataclass(frozen=True)
class Split:
    record_ids: list[str]
    family_ids: list[str]
    labels: list[str]
    vectors: np.ndarray  # float64,step3 存下的向量

    # 轉成 float32 張量給 PyTorch 使用(存檔時是 float64)
    @property
    def x(self) -> torch.Tensor:
        return torch.tensor(self.vectors, dtype=torch.float32)


def load_split(split: str, *, sort_by_id: bool) -> Split:
    """讀取 step3 的嵌入。Fly 訓練依 record_id 排序;E5 基準模型用資料檔原順序。"""

    # 讀 step3 存下的 npz,建立 record_id → 向量 的對照表
    saved = np.load(require(EMBEDDINGS, "step3_embed.py"), allow_pickle=False)
    by_id = dict(zip(saved["record_ids"].tolist(), saved["vectors"]))
    # 取出指定 split 的資料列
    rows = rows_of(load_records(), split)
    # Fly 的訓練依 id 排序(順序固定);E5 基準模型沿用資料檔原順序
    if sort_by_id:
        rows = sorted(rows, key=lambda row: row["id"])
    # 依 rows 的順序,取出 id、情境家族、類別與向量
    return Split(
        [row["id"] for row in rows], [row["scenario_family_id"] for row in rows], [row["label_id"] for row in rows],
        np.stack([by_id[row["id"]] for row in rows]),
    )
