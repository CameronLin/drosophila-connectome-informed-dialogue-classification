#!/usr/bin/env python3
"""把重跑結果和報告採用的原始結果(reference/report_results.json)逐項比對。

判定:
  相同   雜湊一致,或數值差 ≤ 1e-9
  不同   列出前幾個差異;換不同 CPU / 套件版本時,浮點運算可能造成小差異
  未執行 該步驟還沒有結果
"""

from __future__ import annotations

import math
from typing import Any

from flycall.config import (BASELINE_DIR, EMBEDDINGS, GRAPHS, REFERENCE, RESULTS, SUBGRAPH_DIR, T_VALUES, read_json)


# 遞迴比對:expected(原始結果)裡的每一項,都要在 actual(重跑結果)裡找到而且一致。
# 回傳差異說明的清單;空清單 = 完全相同。
def differences(expected: Any, actual: Any, path: str = "") -> list[str]:
    """expected 裡的每一項都要在 actual 裡找到且一致。"""

    # 字典:逐個鍵比對(只檢查 expected 有的鍵;actual 多出來的忽略)
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: 缺少"]
        return [d for key, value in expected.items() for d in differences(value, actual.get(key), f"{path}/{key}")]
    # 串列:長度要相同,再逐項比對
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [f"{path}: 長度不同"]
        return [d for i, (e, a) in enumerate(zip(expected, actual)) for d in differences(e, a, f"{path}/{i}")]
    # 浮點數:誤差在 1e-9 以內視為相同
    if isinstance(expected, float):
        if isinstance(actual, (int, float)) and math.isclose(expected, actual, rel_tol=0.0, abs_tol=1e-9):
            return []
        return [f"{path}: 原始 {expected} / 重跑 {actual}"]
    # 其他型別(字串、整數等)必須完全相等
    return [] if expected == actual else [f"{path}: 原始 {str(expected)[:60]} / 重跑 {str(actual)[:60]}"]


def tuning_view(results: dict) -> dict:
    """從 step5 結果取出要比對的部分。"""

    # 從 step5 的 results.json 取出要比對的部分:選定的學習率、最終 epoch、validation Macro-F1、模型權重雜湊
    view = {}
    for graph, block in results["by_graph"].items():
        view[graph] = {
            "chosen_learning_rate": block["chosen_learning_rate"],
            "final_epochs": block["final_epochs"],
            "validation_macro_f1": {key: [row["validation"]["macro_f1"] for row in value["by_seed"]]
                                    for key, value in block["final"].items() if key != "seeds"},
            "weights": {name: item["state_sha256"] for name, item in results["checkpoints"].items()
                        if name.startswith(graph + "/")},
        }
    return view


# 從 step6 的結果取出要比對的部分:邊改變量的分散程度、A 與 B 的相似度、拿掉抑制邊的影響
def brain_view(results: dict) -> dict:
    return {key: {"spread_sd_log_change": value["edges"]["spread_sd_log_change"],
                  "spearman_a_vs_b": value["edges"]["spearman_log_change"]["fly_a_vs_fly_b_same_seed"],
                  "inhibition_removed": {k: v for k, v in value["lesion"].get("remove_all_inhibitory_edges_drop",
                                                                             {}).items() if k != "by_seed"}}
            for key, value in results["summaries"].items()}


# 比對一個結果檔:檔案不存在 → 未執行;存在 → 與原始結果比對,印出「相同 / 不同」及前 8 項差異
def check(title: str, expected: Any, path, view=lambda value: value) -> bool:
    if not path.exists():
        print(f"[未執行] {title}")
        return True
    found = differences(expected, view(read_json(path)))
    print(f"[{'不同' if found else '相同'}] {title}")
    for line in found[:8]:
        print("    " + line)
    if len(found) > 8:
        print(f"    ... 共 {len(found)} 項")
    return not found


def main() -> int:
    # reference/report_results.json:報告採用的原始結果
    reference = read_json(REFERENCE)
    # 每個 check 回傳 True / False;全部通過才結束碼 0
    ok = [
        check("起始點、子圖、輸入 / 輸出點、正負號", reference["subgraph"], SUBGRAPH_DIR / "selection.json"),
        check("E5 嵌入(train + validation 850 筆)", reference["embeddings"], EMBEDDINGS.parent / "summary.json"),
        check("E5 基準模型 validation", reference["baselines_validation"], BASELINE_DIR / "validation_metrics.json",
              lambda value: {name: metrics["macro_f1"] for name, metrics in value.items()}),
    ]
    # T = 2 與 T = 4 的調參與最終模型
    for t in T_VALUES:
        ok.append(check(f"T={t} 調參、最終模型權重與 validation({' / '.join(GRAPHS)})", reference["tuning"][f"T{t}"],
                        RESULTS / f"T{t}" / "results.json", tuning_view))
    # T = 4 與 T = 2 的差異
    ok.append(check("T=4 對 T=2 的差異", reference["t4_vs_t2"], RESULTS / "t4_vs_t2.json",
                    lambda value: value["deltas"]))
    # T = 2 與 T = 4 的 Fly A / Fly B 腦部比較
    for t in T_VALUES:
        ok.append(check(f"T={t} Fly A / Fly B 腦部比較", reference["brain"][f"T{t}"],
                        RESULTS / f"brain_T{t}" / "results.json", brain_view))
    # test 只有在執行過 step7 --evaluate-test 後才有結果可比對
    ok.append(check("test(僅在執行過 step7 --evaluate-test 時比對)", reference["test"],
                    RESULTS / "test" / "test_results.json",
                    lambda value: {"selected_fly_model": value["selected_fly_model"], "macro_f1": {
                        name: item["macro_f1"] for name, item in value["results"].items()}}))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
