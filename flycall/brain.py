"""訓練後 Fly A 與 Fly B 兩個「腦」的比較:邊的改變、神經元活性、損傷實驗。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from scipy.stats import spearmanr

from .graph_core import FlyA, FlyB, GraphDefinition, SparseGraphCore


def node_states(core: SparseGraphCore, drives: torch.Tensor, *, silenced: torch.Tensor | None = None,
                edge_scale: torch.Tensor | None = None) -> torch.Tensor:
    """與 ``SparseGraphCore.forward`` 相同,但回傳所有節點,並可關掉節點或縮放邊。"""

    # 與 SparseGraphCore.forward(graph_core.py)的運算相同,差別有三:
    # 1. 回傳「所有」節點的活性,而不只是輸出點
    # 2. silenced:被指定的節點每一步都強制歸零(模擬損傷)
    # 3. edge_scale:每條邊的強度乘上係數(0 = 切斷這條邊)
    count = len(core.node_ids)
    hidden = torch.zeros((drives.shape[0], count), dtype=drives.dtype)
    # 把輸入點的驅動值放到對應的節點位置,其他節點為 0
    driven = torch.zeros_like(hidden).index_copy(1, core.input_index, drives)
    # 每個節點的入度(至少 1,避免除以 0);訊息總和除以入度 = 取平均
    degree = core.in_degrees.clamp_min(1).to(dtype=drives.dtype).unsqueeze(0)
    # 帶正負號的邊權重(興奮為正、抑制為負)
    weights = core.signed_edge_weights
    if edge_scale is not None:
        weights = weights * edge_scale
    # keep:1 = 正常、0 = 被關掉的節點
    keep = None if silenced is None else (~silenced).to(drives.dtype).unsqueeze(0)
    # 第 0 步:活性 = tanh(輸入驅動)
    hidden = torch.tanh(driven)
    # 被關掉的節點活性歸零
    if keep is not None:
        hidden = hidden * keep
    # 重複 T 次:每一次訊號多傳一跳
    for _ in range(core.steps):
        # 每條邊傳遞的訊息 = 來源節點的活性 × 邊權重
        messages = hidden.index_select(1, core.source_index) * weights.unsqueeze(0)
        # index_add:把訊息加總到目標節點 → 除以入度(取平均)→ 加上輸入驅動 → tanh 壓到 (−1, 1)
        hidden = torch.tanh(torch.zeros_like(hidden).index_add(1, core.target_index, messages) / degree + driven)
        if keep is not None:
            hidden = hidden * keep
    return hidden


def fly_a_drives(model: FlyA, embeddings: torch.Tensor) -> torch.Tensor:
    # Fly A 的輸入端:L2 正規化 → 線性投影到 32 維 → tanh,得到 32 個輸入點的驅動值
    normalized = embeddings / torch.linalg.vector_norm(embeddings, ord=2, dim=1, keepdim=True)
    return torch.tanh(model.input_projection(normalized))


def fly_a_output(model: FlyA, embeddings: torch.Tensor, **lesion) -> torch.Tensor:
    # 跑完圖的動態,取得全部神經元的活性
    states = node_states(model.graph_core, fly_a_drives(model, embeddings), **lesion)
    # 只取 32 個輸出點的活性,再做 L2 正規化(與 FlyA.forward 一致)
    out = states.index_select(1, model.graph_core.output_index)
    return out / torch.linalg.vector_norm(out, ord=2, dim=1, keepdim=True).clamp_min(1e-12)


def fly_b_logits(model: FlyB, inputs: torch.Tensor, **lesion) -> torch.Tensor:
    # Fly B:輸入經 adapter → 圖核心 → 取輸出點 → readout 得到 5 類 logits
    states = node_states(model.graph_core, model.input_adapter(inputs), **lesion)
    return model.readout(states.index_select(1, model.graph_core.output_index))


def edge_log_change(core: SparseGraphCore, graph: GraphDefinition) -> np.ndarray:
    """每條邊 ln(訓練後強度 / 訓練前強度),不含正負號。"""

    # 重建一個全新(未訓練)的圖核心,取得初始的邊強度
    initial = graph.build_core().edge_gains.detach()
    # 取對數比值:> 0 表示訓練後這條邊變強,< 0 表示變弱
    return torch.log(core.edge_gains.detach() / initial).numpy()


def eta_squared(activations: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """每個神經元活性中,類別間變異所占比例(0–1)。"""

    # η²(eta squared)= 類別間變異 / 總變異,衡量某個神經元的活性有多少能由類別解釋
    values = np.asarray(activations, dtype=np.float64)
    groups = np.asarray(labels)
    # 總變異 = 各樣本與整體平均的平方差總和(每個神經元各一個值)
    total = ((values - values.mean(axis=0)) ** 2).sum(axis=0)
    # 組間變異 = Σ 各類樣本數 × (該類平均 − 整體平均)²
    between = np.zeros(values.shape[1])
    for label in np.unique(groups):
        part = values[groups == label]
        between += len(part) * (part.mean(axis=0) - values.mean(axis=0)) ** 2
    # η² = 組間 / 總變異;總變異幾乎為 0(神經元沒有反應)時記為 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 1e-12, between / total, 0.0)


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    # Spearman 等級相關;若算不出來(例如其中一邊全是常數 → NaN)就回傳 0
    value = spearmanr(first, second).statistic
    return float(value) if np.isfinite(value) else 0.0


def top_set(values: np.ndarray, fraction: float | None = None, count: int | None = None) -> set[int]:
    # 由大到小排序;kind=stable 讓同分時的結果固定
    order = np.argsort(-np.asarray(values), kind="stable")
    # 取前 count 個;沒給 count 就取比例 fraction(至少 1 個)
    size = count if count is not None else max(1, int(round(len(order) * float(fraction))))
    return set(order[:size].tolist())


def jaccard(first: set[int], second: set[int]) -> float:
    # Jaccard = 交集 / 聯集;兩個集合都是空的視為完全相同(1.0)
    union = first | second
    return len(first & second) / len(union) if union else 1.0
