"""以連接圖為骨架的模型:稀疏圖核心、Fly A(降維)、Fly B(分類)。

圖核心:哪些邊存在固定來自連接圖;只訓練每條邊的強度(softplus,恆為正),
正負號由來源神經元決定且不訓練(Dale 原則)。輸入在第 0 步注入,
所以 T 步 = 訊號最多走 T 跳。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .config import SUBGRAPH_DIR, read_json, require
from .metrics import LABEL_ORDER

# 極小常數:避免邊強度剛好等於 0
EPSILON = 1e-6


@dataclass(frozen=True)
class GraphDefinition:
    # 子圖的靜態定義(由 step2 產生的 graph_G*.json 載入)
    # 神經元 ID(500 個)
    node_ids: tuple[int, ...]
    # 輸入點(32 個):文字特徵從這裡注入
    input_node_ids: tuple[int, ...]
    # 輸出點(32 個):讀取這些神經元的活性當作結果
    output_node_ids: tuple[int, ...]
    # 有向邊 (來源, 目標, 突觸數)
    edges: tuple[tuple[int, int, int], ...]
    # (神經元 ID, 正負號):+1 興奮、−1 抑制
    node_signs: tuple[tuple[int, int], ...]
    # T:訊號傳遞的步數
    steps: int = 2

    def build_core(self) -> "SparseGraphCore":
        return SparseGraphCore(self)


def load_graph(name: str, steps: int) -> GraphDefinition:
    """讀取 step2 產生的子圖定義。"""

    # 讀取 JSON,轉成不可變的 tuple
    value = read_json(require(SUBGRAPH_DIR / f"graph_{name}.json", "step2_select_subgraph.py"))
    return GraphDefinition(
        tuple(value["node_ids"]), tuple(value["input_node_ids"]), tuple(value["output_node_ids"]),
        tuple(tuple(edge) for edge in value["edges"]), tuple(tuple(pair) for pair in value["node_signs"]), steps,
    )


def _inverse_softplus(value: float) -> float:
    # softplus 的反函數:softplus(x) = y → x = y + ln(1 − e^−y)。
    # 用來從「想要的初始強度」反推參數的初始值。
    return value + math.log(-math.expm1(-value))


def _initial_raw_edge_parameters(edges, in_degrees: dict[int, int]) -> list[float]:
    """初始強度 = log1p(突觸數),再除以同一目標神經元的平均(平均為 1)。"""

    # 先驗強度 = log(1 + 突觸數):壓縮突觸數的極端差異
    log_priors = [math.log1p(weight) for _, _, weight in edges]
    # 依目標神經元,把進入它的邊分成一組
    incoming: dict[int, list[int]] = {}
    for index, (_, target, _) in enumerate(edges):
        incoming.setdefault(target, []).append(index)
    raw = [0.0] * len(edges)
    for target, indices in incoming.items():
        # 同一個目標神經元的平均先驗(分母是入度)
        mean_prior = math.fsum(log_priors[index] for index in indices) / in_degrees[target]
        for index in indices:
            # 除以平均 → 同一目標的初始強度平均約為 1;再反推成 softplus 之前的原始參數
            raw[index] = _inverse_softplus(log_priors[index] / mean_prior - EPSILON)
    return raw


class SparseGraphCore(nn.Module):
    def __init__(self, graph: GraphDefinition) -> None:
        super().__init__()
        self.node_ids = graph.node_ids
        self.input_node_ids = graph.input_node_ids
        self.output_node_ids = graph.output_node_ids
        self.edges = graph.edges
        self.steps = graph.steps
        # 神經元 ID → 張量位置
        index = {node: position for position, node in enumerate(self.node_ids)}
        # 入度 = 有幾條邊指向該神經元
        in_degrees = {node: 0 for node in self.node_ids}
        for _, target, _ in self.edges:
            in_degrees[target] += 1
        # 每個神經元的正負號(按 node_ids 的順序存成 tuple)
        signs = dict(graph.node_signs)
        self.node_signs = tuple(signs[node] for node in self.node_ids)

        # 輔助函式:把 list 轉成 int64 張量
        def long(values) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.long)

        # register_buffer:不訓練、但會隨模型搬移與存檔的張量。
        # source_index / target_index:第 i 條邊的來源與目標位置,用來做稀疏的訊息傳遞。
        self.register_buffer("source_index", long([index[s] for s, _, _ in self.edges]))
        self.register_buffer("target_index", long([index[t] for _, t, _ in self.edges]))
        self.register_buffer("input_index", long([index[n] for n in self.input_node_ids]))
        self.register_buffer("output_index", long([index[n] for n in self.output_node_ids]))
        self.register_buffer("in_degrees", long([in_degrees[n] for n in self.node_ids]))
        # 整個圖核心「唯一可訓練的參數」:每條邊一個原始值。
        # 經過 softplus 後才是邊強度,所以強度恆為正。
        self.raw_edge_parameters = nn.Parameter(
            torch.tensor(_initial_raw_edge_parameters(self.edges, in_degrees), dtype=torch.float32)
        )
        # 邊的正負號 = 來源神經元的正負號(Dale 原則);固定不訓練
        edge_signs = torch.tensor([self.node_signs[index[s]] for s, _, _ in self.edges], dtype=torch.float32)
        # persistent=False:不存進 checkpoint(可由圖定義重建)
        self.register_buffer("edge_signs", edge_signs, persistent=False)

    @property
    def edge_gains(self) -> torch.Tensor:
        # softplus 保證 > 0,再加 EPSILON 避免剛好是 0
        return F.softplus(self.raw_edge_parameters) + EPSILON

    @property
    def signed_edge_weights(self) -> torch.Tensor:
        # 帶正負號的邊權重:強度 × 正負號
        return self.edge_gains * self.edge_signs

    def forward(self, input_drives: torch.Tensor) -> torch.Tensor:
        # 前向運算(對每筆樣本):
        # hidden(t+1) = tanh( Σ 邊(來源活性 × 帶號強度) / 入度 + 輸入驅動 )
        # 重複 steps 次後,取出輸出點的活性。
        zeros = torch.zeros((input_drives.shape[0], len(self.node_ids)), dtype=input_drives.dtype)
        # 把 32 維輸入放到輸入點的位置,其他節點為 0
        drive = torch.zeros_like(zeros).index_copy(1, self.input_index, input_drives)
        # 入度(至少 1);訊息總和除以入度 = 取平均,避免入度大的神經元訊號過強
        degree = self.in_degrees.clamp_min(1).to(dtype=input_drives.dtype).unsqueeze(0)
        weights = self.signed_edge_weights
        # 初始活性 = tanh(輸入驅動)
        hidden = torch.tanh(drive)
        # 每一步訊號多走一跳,所以 T 步 = 最多 T 跳
        for _ in range(self.steps):
            # 每條邊傳遞的訊息 = 來源活性 × 帶號邊權重
            messages = hidden.index_select(1, self.source_index) * weights.unsqueeze(0)
            # 依目標節點把訊息加總(index_add)
            aggregated = torch.zeros_like(hidden).index_add(1, self.target_index, messages)
            # 取平均後加上輸入驅動(輸入每一步都會再加一次),tanh 限制在 (−1, 1)
            hidden = torch.tanh(aggregated / degree + drive)
        # 只回傳 32 個輸出點的活性
        return hidden.index_select(1, self.output_index)

    def checkpoint_metadata(self) -> dict[str, object]:
        # 內容雜湊:用來確認載入的 checkpoint 與目前的圖、設定完全一致
        def digest(value) -> str:
            return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()

        excitatory_edges = int((self.edge_signs > 0).sum())
        # 這些欄位會存進 checkpoint;載入時逐項比對(見 load_trained),不符就拒絕載入
        return {
            "node_ids": list(self.node_ids),
            "input_node_ids": list(self.input_node_ids),
            "output_node_ids": list(self.output_node_ids),
            "edges": [list(edge) for edge in self.edges],
            "topology_sha256": digest({
                "node_ids": self.node_ids, "input_node_ids": self.input_node_ids,
                "output_node_ids": self.output_node_ids, "edges": self.edges, "node_signs": self.node_signs,
            }),
            "steps": self.steps,
            "epsilon": EPSILON,
            "edge_init": "per-target-mean-one-log1p-inverse-softplus",
            "aggregation": "fixed-indegree-including-self-loops",
            "edge_parameter_count": len(self.edges),
            "step_semantics": "input-at-step-zero (T steps = T hops)",
            "edge_sign_rule": "fixed-by-source-node-dale",
            "node_signs_sha256": digest({"node_ids": self.node_ids, "node_signs": self.node_signs}),
            "excitatory_node_count": sum(1 for value in self.node_signs if value > 0),
            "inhibitory_node_count": sum(1 for value in self.node_signs if value < 0),
            "excitatory_edge_count": excitatory_edges,
            "inhibitory_edge_count": len(self.edges) - excitatory_edges,
        }


class FlyA(nn.Module):
    """降維:384 維 E5 → 圖核心 → 32 維(L2 正規化)。"""

    def __init__(self, embedding_dim: int, graph_core: SparseGraphCore) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        # 可訓練的線性層:384 維 E5 向量 → 32 維(對應 32 個輸入點)
        self.input_projection = nn.Linear(embedding_dim, 32)
        self.graph_core = graph_core

    @property
    def parameter_counts(self) -> dict[str, int]:
        # 參數量 = 線性層 + 圖核心的邊參數(Fly A 沒有 readout)
        adapter = sum(p.numel() for p in self.input_projection.parameters())
        core = self.graph_core.raw_edge_parameters.numel()
        return {"adapter": adapter, "graph_core": core, "readout": 0, "total": adapter + core}

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        # Fly A 流程:L2 正規化 → 線性投影 → tanh → 圖核心 → L2 正規化,輸出 32 維單位向量
        normalized = embeddings / torch.linalg.vector_norm(embeddings, ord=2, dim=1, keepdim=True)
        output = self.graph_core(torch.tanh(self.input_projection(normalized)))
        # 輸出長度為 0 就無法正規化,直接報錯
        norm = torch.linalg.vector_norm(output, ord=2, dim=1, keepdim=True)
        if torch.any(norm <= 0):
            raise FloatingPointError("Fly A 輸出的 L2 norm 為 0。")
        return output / norm

    def checkpoint_metadata(self) -> dict[str, object]:
        return {
            "model_kind": "FlyA",
            "embedding_dim": self.embedding_dim,
            "input_projection_width": 32,
            "projection_parameter_count": self.parameter_counts["adapter"],
            "parameter_counts": self.parameter_counts,
            "graph_core": self.graph_core.checkpoint_metadata(),
        }


class FlyB(nn.Module):
    """分類:輸入(Fly A 的 32 維或 LDA 的 4 維)→ adapter → 圖核心 → 5 類。"""

    def __init__(self, graph_core: SparseGraphCore, input_width: int = 32) -> None:
        super().__init__()
        self.input_width = input_width
        # adapter:把輸入(Fly A 的 32 維或 LDA 的 4 維)投影到 32 個輸入點
        self.input_adapter = nn.Linear(input_width, 32)
        self.graph_core = graph_core
        # readout:32 個輸出點的活性 → 5 個類別的分數(logits)
        self.readout = nn.Linear(32, len(LABEL_ORDER))

    @property
    def parameter_counts(self) -> dict[str, int]:
        adapter = sum(p.numel() for p in self.input_adapter.parameters())
        core = self.graph_core.raw_edge_parameters.numel()
        readout = sum(p.numel() for p in self.readout.parameters())
        return {"adapter": adapter, "graph_core": core, "readout": readout, "total": adapter + core + readout}

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # 輸入 → adapter → 圖核心 → readout;輸出 5 類 logits(尚未經 softmax)
        return self.readout(self.graph_core(self.input_adapter(inputs)))

    def checkpoint_metadata(self) -> dict[str, object]:
        return {
            "model_kind": "FlyB",
            "input_width": self.input_width,
            "output_width": 5,
            "label_order": list(LABEL_ORDER),
            "parameter_counts": self.parameter_counts,
            "graph_core": self.graph_core.checkpoint_metadata(),
        }


def distance_preserving_loss(embeddings: torch.Tensor, representations: torch.Tensor) -> torch.Tensor:
    """兩組向量(各自 L2 正規化後)的兩兩距離均方誤差。"""

    # 兩邊都先 L2 正規化,比較的是「方向」而不是長度
    a = embeddings / torch.linalg.vector_norm(embeddings, ord=2, dim=1, keepdim=True)
    b = representations / torch.linalg.vector_norm(representations, ord=2, dim=1, keepdim=True)
    # pdist = 所有樣本兩兩之間的距離。損失 = 降維前後兩兩距離差的平方平均,
    # 也就是要求降維後樣本之間的相對距離盡量不變。
    return torch.mean((torch.pdist(a, p=2) - torch.pdist(b, p=2)) ** 2)


def load_trained(kind: str, graph: GraphDefinition, path: Path, *, input_width: int = 32) -> nn.Module:
    """載入 step5 存下的最終模型。"""

    # weights_only=True:只載入張量與基本型別,較安全
    payload = torch.load(path, map_location="cpu", weights_only=True)
    # 依 kind 建出同結構的空模型
    model = FlyA(384, graph.build_core()) if kind == "fly_a" else FlyB(graph.build_core(), input_width)
    # 存檔時的圖 / 模型設定與現在不同 → 拒絕載入
    if payload.get("model_metadata") != model.checkpoint_metadata():
        raise SystemExit(f"{path} 與目前的子圖 / 模型設定不符。")
    model.load_state_dict(payload["state_dict"], strict=True)
    # 切到評估模式(不訓練)
    model.eval()
    return model
