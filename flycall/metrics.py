"""固定類別順序與分類指標。"""

from __future__ import annotations

from typing import Any, Sequence

# 五個類別的固定順序:混淆矩陣的列 / 欄、模型輸出的第幾維,全部依這個順序
LABEL_ORDER = (
    "sidewalk_maintenance",
    "road_surface_defect",
    "park_general_maintenance",
    "waste_truck_service",
    "street_cleaning",
)


def classification_metrics(expected: Sequence[str], predicted: Sequence[str]) -> dict[str, Any]:
    """accuracy、Macro-F1、各類指標與混淆矩陣(列 = 實際,欄 = 預測)。"""

    if len(expected) != len(predicted) or not len(expected):
        raise ValueError("expected 與 predicted 必須等長且非空。")
    # 類別名稱 → 矩陣索引
    index_for = {label: index for index, label in enumerate(LABEL_ORDER)}
    # matrix[實際][預測] = 筆數
    matrix = [[0 for _ in LABEL_ORDER] for _ in LABEL_ORDER]
    for actual, guess in zip(expected, predicted):
        matrix[index_for[actual]][index_for[guess]] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    correct = 0
    # 逐類別計算 precision / recall / F1
    for index, label in enumerate(LABEL_ORDER):
        # TP = 對角線;support = 該類實際筆數(列總和);predicted_count = 被預測成該類的筆數(欄總和)
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        # precision = TP / 預測為該類的筆數;recall = TP / 實際為該類的筆數(分母為 0 時記 0)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        # F1 = precision 與 recall 的調和平均
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        correct += true_positive

    # macro_f1 = 五類 F1 的簡單平均(每一類權重相同,不受類別筆數影響)
    return {
        "labels": list(LABEL_ORDER),
        "accuracy": correct / len(expected),
        "macro_f1": sum(f1_values) / len(LABEL_ORDER),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }
