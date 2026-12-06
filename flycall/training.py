"""Fly A / Fly B 的訓練:train 上的分組 5-fold CV,與固定 epoch 的最終訓練。"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
from torch.nn import functional as F

from .config import sha256_file
from .graph_core import FlyA, FlyB, GraphDefinition, distance_preserving_loss
from .metrics import LABEL_ORDER, classification_metrics

# ---- 實驗開始前固定的設定 ----------------------------------------------------
# Fly A 的兩種訓練目標:distance = 只保留距離;distance_supcon = 距離 + 監督式對比損失
OBJECTIVES = ("distance", "distance_supcon")
# SupCon 損失的權重
SUPCON_LAMBDA = 1.0
# 對比損失的溫度(越小,對相似度的差異越敏感)
SUPCON_TEMPERATURE = 0.1
# 候選學習率,由交叉驗證挑選
LEARNING_RATES = (0.001, 0.003, 0.01)
# 每次訓練最多跑幾個 epoch
MAX_EPOCHS = 200
# 早停:held-out 分數連續 25 個 epoch 沒有進步就停止
PATIENCE = 25
# 交叉驗證分成 5 份;SEEDS = 三個隨機種子,每個設定各重複三次
FOLDS = 5
SEEDS = (42, 1337, 2026)
# 分 fold 時用的雜湊 key(固定 → 切法固定、可重現)
CV_KEY = b"FlyCallM37-CV-v1"
# mini-batch 大小;CLIP_NORM = 梯度裁剪的上限,避免梯度爆炸
BATCH_SIZE = 32
CLIP_NORM = 1.0


@contextmanager
def seeded_cpu(seed: int, threads: int = 1) -> Iterator[None]:
    # 暫時設定亂數種子與執行緒數,離開時還原,不影響其他程式
    previous_state = torch.random.get_rng_state()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        yield
    finally:
        torch.random.set_rng_state(previous_state)
        torch.set_num_threads(previous_threads)


def _batches(count: int, generator: torch.Generator) -> list[torch.Tensor]:
    # 每個 epoch 重新打亂,再依 BATCH_SIZE 切批
    batches = list(torch.randperm(count, generator=generator).split(BATCH_SIZE))
    if len(batches) > 1 and len(batches[-1]) == 1:  # 距離損失需要至少兩筆
        batches[-2] = torch.cat((batches[-2], batches[-1]))
        batches.pop()
    return batches


def _step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, loss: torch.Tensor) -> None:
    # 損失出現 NaN / inf 就立刻報錯,不繼續訓練
    if not torch.isfinite(loss):
        raise FloatingPointError("損失不是有限值。")
    # 標準的一步:反向傳播 → 梯度裁剪 → 更新參數
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
    optimizer.step()


def grouped_stratified_folds(family_ids: Sequence[str], labels: Sequence[str]) -> list[int]:
    """分層分組:同一情境家族一定在同一 fold。"""

    # 每個情境家族對應一個類別(同一家族的類別一定相同)
    family_label = dict(zip(family_ids, labels))
    by_label: dict[str, list[str]] = defaultdict(list)
    for family, label in family_label.items():
        by_label[label].append(family)
    # 用帶 key 的雜湊決定家族的順序:固定的「偽隨機」,每次切法都一樣
    order = {f: hashlib.blake2b(f.encode("utf-8"), digest_size=16, key=CV_KEY).digest() for f in family_label}
    assignment: dict[str, int] = {}
    counter = 0
    # 逐類別把家族輪流分配到 0~4 號 fold:
    # 各 fold 的類別比例接近(分層),而且同一個家族不會被拆開(分組)
    for label in LABEL_ORDER:
        for family in sorted(by_label.get(label, []), key=lambda name: (order[name], name)):
            assignment[family] = counter % FOLDS
            counter += 1
    return [assignment[family] for family in family_ids]


def supcon_loss(z: torch.Tensor, y: torch.Tensor, temperature: float = SUPCON_TEMPERATURE) -> torch.Tensor:
    """監督式對比損失(Khosla et al., 2020)。"""

    # 監督式對比損失:同類別的樣本表示要靠近,不同類別的要遠離
    count = z.shape[0]
    # 兩兩相似度:向量已經正規化,內積 = 餘弦相似度;再除以溫度
    logits = (z @ z.T) / temperature
    self_mask = torch.eye(count, dtype=torch.bool)
    # 把對角線(自己跟自己)設成 −∞,不參與比較
    logits = logits.masked_fill(self_mask, float("-inf"))
    # 每一列做 log-softmax
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    # 正樣本 = 類別相同、但不是自己
    positives = (y.unsqueeze(0) == y.unsqueeze(1)) & ~self_mask
    has_positive = positives.any(dim=1)
    # 這個 batch 裡沒有任何同類配對 → 損失為 0(乘 0 保持計算圖)
    if not bool(has_positive.any()):
        return z.sum() * 0.0
    masked = log_prob.masked_fill(~positives, 0.0)
    # 每個錨點:對它所有正樣本的 log 機率取平均
    per_anchor = masked.sum(dim=1)[has_positive] / positives.sum(dim=1)[has_positive]
    # 加負號 → 同類樣本的機率越高,損失越低
    return -per_anchor.mean()


def fly_a_objective(objective: str, x: torch.Tensor, z: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
    # distance:只保留距離;否則再加上 SupCon(乘權重 λ)
    if objective == "distance":
        return distance_preserving_loss(x, z)
    return distance_preserving_loss(x, z) + SUPCON_LAMBDA * supcon_loss(z, y)


@dataclass
class FitResult:
    model: torch.nn.Module
    # 早停選到的 epoch;沒有早停時 = 實際訓練的 epoch 數
    selected_epoch: int


def _snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    # 複製一份權重(不是參考),之後模型繼續訓練也不會改到它
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def fit_fly_a(
    graph: GraphDefinition, x: torch.Tensor, y: torch.Tensor | None, *, objective: str, learning_rate: float,
    seed: int, max_epochs: int = MAX_EPOCHS, select: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> FitResult:
    """有 ``select``(held-out train fold)時早停;沒有時訓練固定 epoch 數。"""

    with seeded_cpu(seed):
        # Fly A 的訓練流程:建模型 → Adam 優化 → 每個 epoch 跑完所有 mini-batch →
        # (若有 held-out)在 held-out 上算損失,做早停並保留最佳權重
        model = FlyA(int(x.shape[1]), graph.build_core())
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        # 專用的亂數產生器,決定每個 epoch 的洗牌順序(與全域亂數分開)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # 早停狀態:目前最佳的損失、其 epoch、其權重、連續沒進步的次數
        best_value, best_epoch, best_state, stale = math.inf, 0, None, 0
        epoch = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            for indices in _batches(int(x.shape[0]), generator):
                batch_y = None if y is None else y.index_select(0, indices)
                batch_x = x.index_select(0, indices)
                optimizer.zero_grad(set_to_none=True)
                _step(model, optimizer, fly_a_objective(objective, batch_x, model(batch_x), batch_y))
            # 沒有 held-out 資料 → 不做早停,直接跑滿 max_epochs
            if select is None:
                continue
            model.eval()
            with torch.no_grad():
                # 在 held-out 上計算損失(越低越好)
                value = float(fly_a_objective(objective, select[0], model(select[0]), select[1]))
            # 有進步 → 記錄最佳並存快照;沒進步 → 累計次數,達到耐心上限就停止
            if value < best_value:
                best_value, best_epoch, stale, best_state = value, epoch, 0, _snapshot(model)
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        # 還原成最佳 epoch 的權重
        if select is not None:
            model.load_state_dict(best_state, strict=True)
        model.eval()
        return FitResult(model, epoch if select is None else best_epoch)


def fit_fly_b(
    graph: GraphDefinition, r: torch.Tensor, y: torch.Tensor, *, learning_rate: float, seed: int,
    max_epochs: int = MAX_EPOCHS, select: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> FitResult:
    """固定輸入表示下訓練 Fly B;早停依 (Macro-F1, −loss)。"""

    with seeded_cpu(seed):
        model = FlyB(graph.build_core(), input_width=int(r.shape[1]))
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # Fly B 的早停依據是 (Macro-F1, −損失) 這個 tuple:先比 F1,F1 一樣再比損失(損失越小越好)
        best_key, best_epoch, best_state, stale = (-math.inf, -math.inf), 0, None, 0
        epoch = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            for indices in _batches(int(r.shape[0]), generator):
                optimizer.zero_grad(set_to_none=True)
                # Fly B 的損失 = 交叉熵(5 類分類)
                _step(model, optimizer, F.cross_entropy(model(r.index_select(0, indices)), y.index_select(0, indices)))
            # 沒有 held-out 資料 → 不做早停,直接跑滿 max_epochs
            if select is None:
                continue
            model.eval()
            with torch.no_grad():
                # 在 held-out 上預測,計算損失與 Macro-F1
                logits = model(select[0])
                value_loss = float(F.cross_entropy(logits, select[1]))
            # 分數 tuple:Python 的 tuple 比較就是先比第一項、同分再比第二項
            key = (macro_f1(select[1], logits.argmax(dim=1)), -value_loss)
            if key > best_key:
                best_key, best_epoch, stale, best_state = key, epoch, 0, _snapshot(model)
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        # 還原成最佳 epoch 的權重
        if select is not None:
            model.load_state_dict(best_state, strict=True)
        model.eval()
        return FitResult(model, epoch if select is None else best_epoch)


# 類別名稱 → 類別編號(依 LABEL_ORDER)
def label_tensor(labels: Sequence[str]) -> torch.Tensor:
    return torch.tensor([LABEL_ORDER.index(label) for label in labels], dtype=torch.long)


def macro_f1(y_true, y_pred) -> float:
    # 編號轉回類別名稱,再交給 classification_metrics 算 Macro-F1
    true = [LABEL_ORDER[int(i)] for i in (y_true.tolist() if isinstance(y_true, torch.Tensor) else y_true)]
    pred = [LABEL_ORDER[int(i)] for i in (y_pred.tolist() if isinstance(y_pred, torch.Tensor) else y_pred)]
    return float(classification_metrics(true, pred)["macro_f1"])


def choose_learning_rate(scores: dict[float, float]) -> float:
    """分數最高者;同分取較小的學習率。"""

    # 以 (−分數, 學習率) 排序取最小:分數最高者勝;同分時取較小的學習率
    return min(scores, key=lambda rate: (-scores[rate], rate))


def median_epoch(epochs: Sequence[int]) -> int:
    ordered = sorted(int(value) for value in epochs)
    middle = len(ordered) // 2
    # 中位數:奇數個取中間值,偶數個取中間兩個的平均
    value = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    # 四捨五入成整數,且至少 1 個 epoch
    return max(1, int(math.floor(value + 0.5)))


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    """模型權重的內容雜湊,用來確認重跑結果逐位元相同。"""

    digest = hashlib.sha256()
    # 依名稱排序,逐個把名稱與權重位元組放進雜湊 → 權重只要有一個位元不同,雜湊就不同
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_checkpoint(path: Path, model: torch.nn.Module, metadata: dict[str, Any]) -> dict[str, str]:
    # 存檔內容:格式版本、訓練資訊、模型結構資訊(載入時比對)、權重
    payload = {"schema_version": 1, "metadata": metadata,
               "model_metadata": model.checkpoint_metadata(), "state_dict": model.state_dict()}
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先寫到暫存檔,再改名成正式檔名:就算寫到一半失敗,也不會留下壞掉的檔案
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = stream.name
        torch.save(payload, stream)
    for attempt in range(6):  # Windows 雲端同步 / 索引程式可能短暫鎖住新檔案
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1 * 2 ** attempt)
    # 回傳檔案雜湊與權重雜湊,記錄在 results.json,verify.py 靠它確認重跑結果相同
    return {"file_sha256": sha256_file(path), "state_sha256": state_sha256(model.state_dict())}
