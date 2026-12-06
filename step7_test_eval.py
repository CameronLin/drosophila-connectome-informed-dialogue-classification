#!/usr/bin/env python3
"""Step 7:test 150 筆的最終評估(重現報告中的 test 數字)。

流程固定:先只用 validation 鎖定候選名單與選模規則,並從存檔模型重算 validation
(必須完全一致),之後才讀 test。

  python step7_test_eval.py                    # 只做鎖定與 validation 核對,不讀 test
  python step7_test_eval.py --evaluate-test    # 讀 test,每個候選評分一次

研究規則:test 只拿來做最後回報。看過 test 結果後,不可以再回頭改模型、設定或資料;
原始實驗已在 2026-11-14 評估過一次,這裡的用途只有重現那一次。
"""

from __future__ import annotations

import argparse
import math
import statistics
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import torch

from flycall import e5
from flycall.classical import fit_lda, run_svm
from flycall.config import BASELINE_DIR, GRAPHS, RESULTS, T_VALUES, read_json, require, sha256_file, sha256_json, write_json
from flycall.dataset import VERSION, load_records, rows_of, source_sha256
from flycall.graph_core import load_graph, load_trained
from flycall.metrics import LABEL_ORDER, classification_metrics
from flycall.training import OBJECTIVES, SEEDS
from step4_baselines import predict as baseline_predict

# 六種流程 = {LDA, Fly A(distance), Fly A(distance+SupCon)} × {SVM, Fly B}
PIPELINES = ("lda_to_svm", *[f"fly_a_{o}_to_svm" for o in OBJECTIVES], "lda_to_fly_b",
             *[f"fly_a_{o}_to_fly_b" for o in OBJECTIVES])
# 三個不使用連接圖的 E5 基準模型(見 step4)
BASELINES = ("e5_logistic_regression", "e5_mlp", "e5_lda_logistic")
# 選模規則:在讀 test 之前就固定;test 分數不會改變選擇
SELECTION_RULE = ("選定的 Fly 模型 = 所有 *_to_fly_b 流程(任一 T、任一圖)中,三個 seed 平均 validation Macro-F1 最高者;"
                  "同分依 T、圖、流程的順序。讀 test 之前固定;test 分數不改變選擇。")


def predict(run, graph_name: str, steps: int, pipeline: str, seed: int, train, x_eval: torch.Tensor,
            labels_eval: list[str]) -> list[str]:
    # 預測一組(圖、T、流程、seed):先降維,再分類
    graph = load_graph(graph_name, steps)
    base = run / "checkpoints" / graph_name
    # 第一階段:降維。LDA 只用 train 做 fit;Fly A 用存檔的模型
    if pipeline.startswith("lda_"):
        tr_x, ev_x = fit_lda(train.x.numpy(), train.labels, x_eval.numpy())
    else:
        # 從流程名稱取出 Fly A 的目標,例如 fly_a_distance_to_svm → distance
        objective = pipeline.removeprefix("fly_a_").rsplit("_to_", 1)[0]
        fly_a = load_trained("fly_a", graph, base / f"fly_a_{objective}" / f"seed-{seed}.pt")
        with torch.no_grad():
            tr_x = fly_a(train.x).numpy().astype(np.float64)
            ev_x = fly_a(x_eval).numpy().astype(np.float64)
    # 第二階段:SVM 直接預測;或載入 Fly B 取最大的分數
    if pipeline.endswith("_to_svm"):
        return run_svm(tr_x, train.labels, ev_x, labels_eval)[0]
    # kind = Fly B 的輸入種類(lda / fly_a_distance / fly_a_distance_supcon)
    kind = pipeline.rsplit("_to_", 1)[0]
    fly_b = load_trained("fly_b", graph, base / f"fly_b_on_{kind}" / f"seed-{seed}.pt", input_width=ev_x.shape[1])
    with torch.no_grad():
        index = fly_b(torch.tensor(ev_x, dtype=torch.float32)).argmax(dim=1).tolist()
    return [LABEL_ORDER[i] for i in index]


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.fmean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluate-test", action="store_true", help="鎖定後讀取 test 並評分")
    args = parser.parse_args()
    out = RESULTS / "test"
    # 已經評估過 test 就拒絕再評估:test 只能看一次
    if (out / "test_results.json").exists():
        raise SystemExit(f"{out} 已有 test 結果,不重複評估。")
    out.mkdir(parents=True, exist_ok=True)

    # 資料:train(LDA 與 SVM 需要重新 fit)與 validation
    train = e5.load_split("train", sort_by_id=True)
    validation = e5.load_split("validation", sort_by_id=True)
    # step5 的結果資料夾與紀錄(T2、T4)
    runs = {t: RESULTS / f"T{t}" for t in T_VALUES}
    tuning = {t: read_json(require(run / "results.json", "step5_train.py")) for t, run in runs.items()}

    # 1) 鎖定:只用 validation
    # candidates:候選名單;validation_scores:各候選的 validation 平均 Macro-F1
    candidates, validation_scores, checkpoints = [], {}, {}
    # 候選 = 2 個 T × 2 張圖 × 6 種流程(+ 3 個基準)
    for steps in T_VALUES:
        for graph in [g for g in GRAPHS if g in tuning[steps]["by_graph"]]:
            for pipeline in PIPELINES:
                name = f"T{steps}/{graph}/{pipeline}"
                candidates.append(name)
                # stored = step5 當時記錄的分數;recomputed = 現在從存檔模型重新算出的分數
                stored = [r["validation"]["macro_f1"]
                          for r in tuning[steps]["by_graph"][graph]["final"][pipeline]["by_seed"]]
                recomputed = [classification_metrics(validation.labels, predict(
                    runs[steps], graph, steps, pipeline, seed, train, validation.x, validation.labels))["macro_f1"]
                    for seed in SEEDS]
                # 兩者必須一致;不一致就代表存檔模型或資料有問題 → 中止,不讀 test
                if any(not math.isclose(a, b, abs_tol=1e-9) for a, b in zip(stored, recomputed)):
                    raise SystemExit(f"{name} 的 validation 無法從存檔模型重現:{stored} vs {recomputed}")
                # 以 step5 記錄的三個 seed 的平均作為該候選的 validation 分數
                validation_scores[name] = statistics.fmean(stored)
        checkpoints[f"T{steps}"] = tuning[steps]["checkpoints"]
    # 基準模型沒有 checkpoint 的 state 雜湊,直接記錄檔案雜湊
    for name in BASELINES:
        candidates.append(name)
        checkpoints[name] = sha256_file(require(BASELINE_DIR / f"{name}.joblib", "step4_baselines.py"))
    fly_b = [name for name in candidates if name.endswith("_to_fly_b")]
    # 選模:所有 Fly B 流程中,validation 平均 Macro-F1 最高者(同分保留名單中較前面的)
    selected = max(fly_b, key=validation_scores.__getitem__)  # 同分時保留名單順序
    # 鎖定檔 lock.json:候選名單、選模規則、選定結果、模型檔雜湊。先寫入,之後才讀 test
    lock = {"dataset_version": VERSION, "dataset_sha256": source_sha256(), "candidates": candidates,
            "selection_rule": SELECTION_RULE, "selected_fly_model": selected,
            "validation_macro_f1": validation_scores, "checkpoints": checkpoints}
    # 設定指紋 = 以上內容的雜湊;test 結果檔會引用它,證明是在鎖定之後評估的
    lock["configuration_fingerprint"] = sha256_json(lock)
    lock["locked_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "lock.json", lock)
    print(f"已鎖定 {len(candidates)} 個候選;選定 {selected};validation 完全重現。")
    # 沒加 --evaluate-test 就到此為止,test 資料完全沒被讀取
    if not args.evaluate_test:
        print("未讀取 test。要評估請加 --evaluate-test。")
        return 0

    # 2) 讀 test、編碼(向量不寫入快取)、每個候選評分一次
    # 依 id 排序,讓 test 的處理順序固定
    rows = sorted(rows_of(load_records(), "test"), key=lambda row: row["id"])
    labels = [row["label_id"] for row in rows]
    # 編碼 test 逐字稿;向量只存在記憶體,不寫入快取。
    # 注意:這裡不做 renormalize,與 train / validation 的處理方式不同(為了重現原始那一次的結果)
    vectors = e5.encode([row["transcript"] for row in rows])
    x_test = torch.tensor(vectors, dtype=torch.float32)
    results: dict[str, Any] = {}
    # 每個候選只評分一次:基準模型只有一個;Fly 流程每個 seed 各一個模型,再取平均與標準差
    for name in candidates:
        if name in BASELINES:
            payload = joblib.load(BASELINE_DIR / f"{name}.joblib")
            per_seed = [classification_metrics(labels, baseline_predict(payload, x_test.numpy().astype(np.float64)))]
        else:
            # 候選名稱格式:T2/G1/fly_a_distance_to_fly_b → 拆成 T、圖、流程
            t_name, graph, pipeline = name.split("/")
            steps = int(t_name[1:])
            per_seed = [classification_metrics(labels, predict(runs[steps], graph, steps, pipeline, seed, train,
                                                               x_test, labels)) for seed in SEEDS]
        # 記錄 Macro-F1 與 accuracy 的平均、標準差,以及各 seed 的完整指標
        results[name] = {"macro_f1": mean_sd([m["macro_f1"] for m in per_seed]),
                         "accuracy": mean_sd([m["accuracy"] for m in per_seed]), "by_seed": per_seed}
    # 寫出 test 結果,並附上鎖定時的設定指紋
    write_json(out / "test_results.json", {
        "dataset_version": VERSION, "test_records": len(rows), "selected_fly_model": selected,
        "configuration_fingerprint": lock["configuration_fingerprint"], "results": results,
        "created_at_utc": datetime.now(timezone.utc).isoformat()})
    # 產生 report.md:選定模型的 test 分數,以及所有候選的 validation / test 對照表
    lines = ["# Test 評估（資料 v2.0.0，G1 / G2）", "",
             f"選定的 Fly 模型：`{selected}` → test Macro-F1 {results[selected]['macro_f1']['mean']:.4f} "
             f"± {results[selected]['macro_f1']['std']:.4f}", "",
             "| 候選 | validation Macro-F1 | test Macro-F1 (mean ± sd) | test accuracy |", "|---|---:|---:|---:|"]
    for name in candidates:
        value = validation_scores.get(name)
        r = results[name]
        lines.append(f"| {name} | {'' if value is None else f'{value:.4f}'} | {r['macro_f1']['mean']:.4f} ± "
                     f"{r['macro_f1']['std']:.4f} | {r['accuracy']['mean']:.4f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"test 評估完成:{selected} Macro-F1 {results[selected]['macro_f1']['mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
