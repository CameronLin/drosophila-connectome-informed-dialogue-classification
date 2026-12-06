"""傳統方法對照(LDA、SVM)與跨 seed 的統計。"""

from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .metrics import classification_metrics

# SVM 的固定參數(不調參):RBF 核、C = 1、gamma 依特徵數與變異自動設定
SVM_PARAMETERS = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "decision_function_shape": "ovr"}
# 5 類的 LDA 最多降到 5 − 1 = 4 維
LDA_COMPONENTS = 4
# 判定「差異一致」的門檻:平均差值至少 0.02
CONSISTENT_DELTA_THRESHOLD = 0.02


def fit_lda(train: np.ndarray, train_labels: Sequence[str], other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LDA(4 維)只在 train 上 fit,再用 train 的平均 / 標準差做 z-score。"""

    # LDA 是監督式降維:找出最能分開各類別的方向
    lda = LinearDiscriminantAnalysis(solver="svd", n_components=LDA_COMPONENTS)
    # 只用 train 做 fit;other(validation / test)只做 transform,不讓它影響模型
    train_reduced = lda.fit_transform(np.asarray(train, dtype=np.float64), np.asarray(list(train_labels)))
    other_reduced = lda.transform(np.asarray(other, dtype=np.float64))
    # 用 train 的平均 / 標準差做 z-score,other 套用同一組數值
    mean, scale = train_reduced.mean(axis=0), train_reduced.std(axis=0)
    return (train_reduced - mean) / scale, (other_reduced - mean) / scale


def run_svm(train: np.ndarray, train_labels: Sequence[str], other: np.ndarray,
            other_labels: Sequence[str]) -> tuple[list[str], dict[str, Any]]:
    """StandardScaler + RBF SVC(固定參數,只在 train 上 fit)。"""

    # Pipeline:先 StandardScaler 標準化,再接 RBF-SVM;標準化的統計量只來自 train
    model = make_pipeline(StandardScaler(), SVC(**SVM_PARAMETERS))
    model.fit(np.asarray(train, dtype=np.float64), np.asarray(list(train_labels)))
    # 預測類別,並計算 accuracy / Macro-F1 / 混淆矩陣
    predictions = [str(value) for value in model.predict(np.asarray(other, dtype=np.float64))]
    return predictions, classification_metrics([str(v) for v in other_labels], predictions)


def summarize(values: Sequence[float]) -> dict[str, float]:
    # 確認每個值都是有限數字(沒有 NaN / inf)
    checked = [float(value) for value in values]
    if not checked or not all(math.isfinite(value) for value in checked):
        raise ValueError("統計值必須是有限且非空。")
    return {"mean": statistics.fmean(checked), "sample_std": statistics.stdev(checked) if len(checked) > 1 else 0.0}


def paired_delta(first: Sequence[float], second: Sequence[float]) -> dict[str, Any]:
    """逐 seed 差值;三個 seed 同號且 |平均| ≥ 0.02 才算「一致」。"""

    # 逐 seed 的差值:first − second(兩邊用同一個 seed 配對)
    deltas = [float(a) - float(b) for a, b in zip(first, second)]
    mean = statistics.fmean(deltas)
    # 三個 seed 的差值全正或全負(方向一致)
    same_sign = all(d > 0 for d in deltas) or all(d < 0 for d in deltas)
    # 方向一致,而且平均差值的絕對值 ≥ 0.02,才算「一致」;否則記為「不明確」
    consistent = same_sign and abs(mean) >= CONSISTENT_DELTA_THRESHOLD
    return {"per_seed": deltas, "mean": mean, "consistent": consistent,
            "verdict": "consistent" if consistent else "unclear"}
