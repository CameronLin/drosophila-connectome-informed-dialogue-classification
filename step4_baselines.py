#!/usr/bin/env python3
"""Step 4:不用連接圖的 E5 基準模型(邏輯迴歸、MLP、LDA → 邏輯迴歸),seed 42。"""

from __future__ import annotations

import joblib
import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from torch import nn

from flycall.config import BASELINE_DIR, new_output_dir, write_json
from flycall.e5 import load_split
from flycall.metrics import LABEL_ORDER, classification_metrics

# 基準模型使用的亂數種子
SEED = 42


def predict(payload: dict, x: np.ndarray) -> list[str]:
    # 三種模型格式:LDA + 分類器(兩階段)/ PyTorch MLP / 一般 sklearn 模型
    if "lda" in payload:
        return [str(v) for v in payload["classifier"].predict(payload["lda"].transform(x))]
    if isinstance(payload["model"], nn.Module):
        with torch.no_grad():
            index = payload["model"](torch.tensor(x, dtype=torch.float32)).argmax(dim=1).tolist()
        return [LABEL_ORDER[i] for i in index]
    return [str(v) for v in payload["model"].predict(x)]


# 邏輯迴歸:L2 正規化強度 C = 1,最多迭代 1000 次
def logistic() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=SEED)


def fit_mlp(x: np.ndarray, labels: list[str]) -> nn.Module:
    # 資料轉成張量:x = 384 維向量,y = 類別編號
    x_train = torch.tensor(x, dtype=torch.float32)
    y_train = torch.tensor([LABEL_ORDER.index(label) for label in labels], dtype=torch.long)
    # fork_rng:亂數種子只在這個區塊內有效,離開後還原
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        # MLP:384 → 16 個隱藏單元 → ReLU → 5 類
        model = nn.Sequential(nn.Linear(x_train.shape[1], 16), nn.ReLU(), nn.Linear(16, len(LABEL_ORDER)))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        model.train()
        # 全批次訓練 80 步(資料量小,不分 mini-batch)
        for _ in range(80):
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(x_train), y_train).backward()
            optimizer.step()
        model.eval()
    return model


def main() -> int:
    torch.set_num_threads(1)
    # 基準模型用資料檔的原順序(sort_by_id=False)
    train = load_split("train", sort_by_id=False)
    validation = load_split("validation", sort_by_id=False)
    new_output_dir(BASELINE_DIR)
    # 類別名稱的陣列,給 sklearn 使用
    labels = np.asarray(train.labels)

    # LDA 先降到 4 維(只用 train fit),再接邏輯迴歸
    lda = LinearDiscriminantAnalysis(solver="svd", n_components=4)
    reduced = lda.fit_transform(train.vectors, labels)
    # 三個不使用連接圖的基準:
    # 1. E5 向量 → 邏輯迴歸
    # 2. E5 向量 → MLP
    # 3. E5 向量 → LDA(4 維)→ 邏輯迴歸
    models = {
        "e5_logistic_regression": {"model": logistic().fit(train.vectors, labels)},
        "e5_mlp": {"model": fit_mlp(train.vectors, train.labels)},
        "e5_lda_logistic": {"lda": lda, "classifier": logistic().fit(reduced, labels)},
    }
    metrics = {}
    # 存下模型,並在 validation 上計算指標
    for name, payload in models.items():
        joblib.dump(payload, BASELINE_DIR / f"{name}.joblib", compress=3)
        metrics[name] = classification_metrics(validation.labels, predict(payload, validation.vectors))
        print(f"{name}: validation Macro-F1 {metrics[name]['macro_f1']:.4f}")
    write_json(BASELINE_DIR / "validation_metrics.json", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
