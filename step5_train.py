#!/usr/bin/env python3
"""Step 5:在 G1、G2 上分別調參與訓練 Fly A / Fly B(T = 2 與 T = 4)。

每張圖三個階段(只有最後的最終模型會看 validation,test 完全不讀):
  A. Fly A:train 分組 5-fold CV(3 個學習率 × 3 seeds),用固定 SVM 評分
  B. Fly B:同樣的 CV,輸入分別是 LDA 4 維、Fly A(distance)、Fly A(distance+SupCon)
  C. 最終訓練:全部 train、固定 epoch(CV 的中位數),validation 每個模型讀一次

  python step5_train.py              # T=2 再 T=4(單機約 1.5–2 小時)
  python step5_train.py --steps 2    # 兩個 T 可以開兩個終端機同時跑
"""

from __future__ import annotations

import argparse
import statistics
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch

from flycall import training as tr
from flycall.classical import fit_lda, paired_delta, run_svm, summarize
from flycall.config import GRAPHS, RESULTS, T_VALUES, new_output_dir, read_json, write_json
from flycall.dataset import VERSION, source_sha256
from flycall.e5 import load_split
from flycall.graph_core import GraphDefinition, distance_preserving_loss, load_graph
from flycall.metrics import LABEL_ORDER, classification_metrics

# 六種「降維方法 → 分類器」組合:鍵名用於 results.json,後面是報告中的顯示名稱
METRIC_ROWS = (
    ("fly_a_distance_to_svm", "Fly A（distance）→ SVM"),
    ("fly_a_distance_supcon_to_svm", "Fly A（distance+SupCon）→ SVM"),
    ("lda_to_svm", "LDA → SVM（參考，與圖無關）"),
    ("lda_to_fly_b", "LDA → Fly B"),
    ("fly_a_distance_to_fly_b", "Fly A（distance）→ Fly B"),
    ("fly_a_distance_supcon_to_fly_b", "Fly A（distance+SupCon）→ Fly B"),
)
# 報告中「G2 − G1」比較的標題(G2 比 G1 多了抑制)
INHIBITION = "加入抑制（G2 − G1）"


def run_graph(name: str, graph: GraphDefinition, data: dict[str, Any], max_epochs: int, log) -> dict[str, Any]:
    # data 的內容:xtr / xval = E5 向量張量;ytr = 類別編號張量;
    # labels_* = 類別名稱;folds = 每筆 train 資料屬於第幾個 fold
    xtr, ytr, labels_tr, folds = data["xtr"], data["ytr"], data["labels_tr"], data["folds"]
    xval, labels_val = data["xval"], data["labels_val"]
    # fold_index[f] = (訓練列索引, held-out 列索引):用第 f 個 fold 當驗證,其餘 4 個當訓練
    rows = np.arange(len(labels_tr))
    fold_index = [(rows[np.asarray(folds) != f], rows[np.asarray(folds) == f]) for f in range(tr.FOLDS)]

    # 依列索引取出類別名稱
    def pick(indices) -> list[str]:
        return [labels_tr[i] for i in indices]

    # ---- A:Fly A 分組 CV --------------------------------------------------
    cv_a: dict[str, Any] = {}
    # 暫存每個 fold 訓練出的 Fly A 表示,B 階段直接重用,不必重新訓練
    fold_reps: dict[tuple, torch.Tensor] = {}
    # 兩種目標 × 三個學習率 × 三個 seed × 5 個 fold:全部跑一遍
    for objective in tr.OBJECTIVES:
        cv_a[objective] = {}
        for rate in tr.LEARNING_RATES:
            # per_seed:每個 seed 的 OOF Macro-F1;epochs:每次訓練早停選到的 epoch
            per_seed, epochs = [], []
            for seed in tr.SEEDS:
                # OOF(out-of-fold)預測:每一筆 train 資料,都由「沒看過它」的模型來預測
                oof = [None] * len(labels_tr)
                for fold, (train_rows, held_rows) in enumerate(fold_index):
                    tr_t, he_t = torch.from_numpy(train_rows), torch.from_numpy(held_rows)
                    # distance_supcon 需要類別標籤;distance 完全不用標籤
                    supervised = objective == "distance_supcon"
                    # 訓練 Fly A:在 5 個 fold 的訓練部分 fit,用 held-out fold 的損失早停
                    fit = tr.fit_fly_a(
                        graph, xtr[tr_t], ytr[tr_t] if supervised else None, objective=objective,
                        learning_rate=rate, seed=seed, max_epochs=max_epochs,
                        select=(xtr[he_t], ytr[he_t] if supervised else None),
                    )
                    epochs.append(fit.selected_epoch)
                    with torch.no_grad():
                        # 對全部 train 算 Fly A 的輸出(32 維),之後依 fold 取用
                        z = fit.model(xtr).detach()
                    fold_reps[(objective, rate, seed, fold)] = z
                    # 用固定參數的 SVM 評分:在訓練 fold 上 fit,預測 held-out fold
                    predictions, _ = run_svm(z[tr_t].numpy(), pick(train_rows), z[he_t].numpy(), pick(held_rows))
                    for row, label in zip(held_rows, predictions):
                        oof[row] = label
                # 把 5 個 fold 的 OOF 預測合起來,算整份 train 的 Macro-F1(每個 seed 一個分數)
                per_seed.append(float(classification_metrics(labels_tr, oof)["macro_f1"]))
            # 記錄各 seed 的分數、平均、以及早停的 epoch
            cv_a[objective][str(rate)] = {"oof_macro_f1_by_seed": per_seed, "mean": statistics.fmean(per_seed),
                                          "selected_epochs": epochs}
            log(f"{name} A {objective} lr={rate}: OOF SVM F1 {statistics.fmean(per_seed):.4f}")
    # 每種目標,挑 OOF 平均分數最高的學習率
    chosen_a = {o: tr.choose_learning_rate({r: cv_a[o][str(r)]["mean"] for r in tr.LEARNING_RATES})
                for o in tr.OBJECTIVES}

    # ---- B:Fly B 分組 CV(每個 fold 重新 fit LDA;Fly A 用選定的學習率)---
    # Fly B 在某個 (seed, fold) 的輸入:
    # lda → 每個 fold 重新 fit LDA(避免 held-out 的資訊洩漏);
    # fly_a_* → 取 A 階段用選定學習率訓練好的表示
    def fold_input(kind: str, seed: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
        train_rows, held_rows = fold_index[fold]
        if kind == "lda":
            return fit_lda(xtr[train_rows].numpy(), pick(train_rows), xtr[held_rows].numpy())
        objective = kind.removeprefix("fly_a_")
        z = fold_reps[(objective, chosen_a[objective], seed, fold)].numpy().astype(np.float64)
        return z[train_rows], z[held_rows]

    # Fly B 的三種輸入:LDA 4 維、Fly A(distance)32 維、Fly A(distance+SupCon)32 維
    inputs = ("lda", *[f"fly_a_{o}" for o in tr.OBJECTIVES])
    # cv_b 的結構:每種輸入 → SVM 的 OOF 分數 + 各學習率下 Fly B 的 OOF 分數
    cv_b: dict[str, Any] = {}
    for kind in inputs:
        cv_b[kind] = {"svm_oof_macro_f1_by_seed": []}
        # 預先算好每個 (seed, fold) 的輸入,SVM 與 Fly B 共用
        cache = {(seed, fold): fold_input(kind, seed, fold) for seed in tr.SEEDS for fold in range(tr.FOLDS)}
        for seed in tr.SEEDS:
            oof = [None] * len(labels_tr)
            for fold, (train_rows, held_rows) in enumerate(fold_index):
                tr_x, he_x = cache[(seed, fold)]
                predictions, _ = run_svm(tr_x, pick(train_rows), he_x, pick(held_rows))
                for row, label in zip(held_rows, predictions):
                    oof[row] = label
            cv_b[kind]["svm_oof_macro_f1_by_seed"].append(float(classification_metrics(labels_tr, oof)["macro_f1"]))
        # Fly B:每個學習率各做一次交叉驗證,以 OOF Macro-F1 選擇
        for rate in tr.LEARNING_RATES:
            per_seed, epochs = [], []
            for seed in tr.SEEDS:
                # OOF 預測的類別編號
                oof_index = [0] * len(labels_tr)
                for fold, (train_rows, held_rows) in enumerate(fold_index):
                    tr_x, he_x = cache[(seed, fold)]
                    held_x = torch.tensor(he_x, dtype=torch.float32)
                    tr_t, he_t = torch.from_numpy(train_rows), torch.from_numpy(held_rows)
                    # 訓練 Fly B:早停依 held-out fold 的 Macro-F1
                    fit = tr.fit_fly_b(graph, torch.tensor(tr_x, dtype=torch.float32), ytr[tr_t], learning_rate=rate,
                                       seed=seed, max_epochs=max_epochs, select=(held_x, ytr[he_t]))
                    epochs.append(fit.selected_epoch)
                    with torch.no_grad():
                        predicted = fit.model(held_x).argmax(dim=1).tolist()
                    for row, index in zip(held_rows, predicted):
                        oof_index[row] = index
                per_seed.append(tr.macro_f1(ytr, oof_index))
            cv_b[kind][str(rate)] = {"oof_macro_f1_by_seed": per_seed, "mean": statistics.fmean(per_seed),
                                     "selected_epochs": epochs}
            log(f"{name} B {kind} lr={rate}: OOF Fly B F1 {statistics.fmean(per_seed):.4f}")
    # 每種輸入,挑 OOF 平均分數最高的學習率
    chosen_b = {k: tr.choose_learning_rate({r: cv_b[k][str(r)]["mean"] for r in tr.LEARNING_RATES}) for k in inputs}

    # ---- C:最終訓練,validation 每個模型只讀一次 ----------------------------
    # 階段 C:用全部 train 訓練最終模型,各模型在 validation 上只讀一次
    final: dict[str, Any] = {"seeds": list(tr.SEEDS)}
    # 最終訓練的 epoch 數 = 各 fold 早停 epoch 的中位數
    # (最終模型用全部 train,沒有 held-out 資料可以早停,所以用 CV 估出的 epoch 數)
    epochs_a = {o: tr.median_epoch(cv_a[o][str(chosen_a[o])]["selected_epochs"]) for o in tr.OBJECTIVES}
    epochs_b = {k: tr.median_epoch(cv_b[k][str(chosen_b[k])]["selected_epochs"]) for k in inputs}
    # LDA 參考線:用全部 train 做 fit,轉換 train 與 validation
    lda_train, lda_validation = fit_lda(xtr.numpy(), labels_tr, xval.numpy())
    # LDA 與連接圖無關,所以三個 seed 的成績相同
    _, lda_svm = run_svm(lda_train, labels_tr, lda_validation, labels_val)
    final["lda_to_svm"] = {"by_seed": [{"seed": seed, "validation": lda_svm} for seed in tr.SEEDS]}
    # 暫存各 (目標, seed) 的 Fly A 最終表示,等一下給 Fly B 當輸入
    representations: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    # 最終 Fly A:每個目標 × 每個 seed 訓練一個模型
    for objective in tr.OBJECTIVES:
        out = []
        for seed in tr.SEEDS:
            # 用全部 train、固定 epoch 數訓練最終 Fly A
            fit = tr.fit_fly_a(graph, xtr, ytr if objective == "distance_supcon" else None, objective=objective,
                               learning_rate=chosen_a[objective], seed=seed, max_epochs=epochs_a[objective])
            with torch.no_grad():
                ztr, zval = fit.model(xtr).detach(), fit.model(xval).detach()
                # stress = validation 上的距離保留損失(越低,代表降維後越能保留原本的距離)
                stress = float(distance_preserving_loss(xval, zval))
            representations[(objective, seed)] = (ztr.numpy().astype(np.float64), zval.numpy().astype(np.float64))
            # Fly A 表示 → SVM,在 validation 上評分
            _, metrics = run_svm(representations[(objective, seed)][0], labels_tr,
                                 representations[(objective, seed)][1], labels_val)
            out.append({"seed": seed, "validation": metrics, "validation_distance_stress": stress})
            # 存下模型 checkpoint 與訓練設定(之後 step6、step7 會載入)
            data["save"](f"{name}/fly_a_{objective}/seed-{seed}.pt", fit.model, {
                "task": f"fly_a_{objective}", "graph": name, "seed": seed, "learning_rate": chosen_a[objective],
                "epochs": epochs_a[objective],
                "supcon_lambda": tr.SUPCON_LAMBDA if objective == "distance_supcon" else None})
        final[f"fly_a_{objective}_to_svm"] = {"by_seed": out}
    # 最終 Fly B:每種輸入 × 每個 seed 訓練一個模型,在 validation 上評分
    for kind in inputs:
        out = []
        for seed in tr.SEEDS:
            # 輸入來源:LDA 的 4 維,或 Fly A 的 32 維表示
            if kind == "lda":
                tr_x, val_x = lda_train, lda_validation
            else:
                tr_x, val_x = representations[(kind.removeprefix("fly_a_"), seed)]
            fit = tr.fit_fly_b(graph, torch.tensor(tr_x, dtype=torch.float32), ytr, learning_rate=chosen_b[kind],
                               seed=seed, max_epochs=epochs_b[kind])
            with torch.no_grad():
                # Fly B 輸出 5 類分數,取最大者為預測類別
                predicted = fit.model(torch.tensor(val_x, dtype=torch.float32)).argmax(dim=1).tolist()
            metrics = classification_metrics(labels_val, [LABEL_ORDER[i] for i in predicted])
            out.append({"seed": seed, "validation": metrics})
            data["save"](f"{name}/fly_b_on_{kind}/seed-{seed}.pt", fit.model, {
                "task": "fly_b", "input": kind, "graph": name, "seed": seed,
                "learning_rate": chosen_b[kind], "epochs": epochs_b[kind]})
        final[f"{kind}_to_fly_b"] = {"by_seed": out}
    # 印出各組合在 validation 上的平均 Macro-F1
    log(f"{name} final: " + ", ".join(f"{key} {statistics.fmean(f1_list(final[key])):.4f}" for key, _ in METRIC_ROWS))
    return {"cv_fly_a": cv_a, "cv_fly_b": cv_b, "chosen_learning_rate": {"fly_a": chosen_a, "fly_b": chosen_b},
            "final_epochs": {"fly_a": epochs_a, "fly_b": epochs_b}, "final": final}


def f1_list(block: dict[str, Any], metric: str = "macro_f1") -> list[float]:
    return [float(row["validation"][metric]) for row in block["by_seed"]]


def analyse(by_graph: dict[str, Any]) -> dict[str, Any]:
    # summary:每張圖、每種組合的 Macro-F1 與 accuracy 的平均與標準差
    summary = {g: {key: {m: summarize(f1_list(r["final"][key], m)) for m in ("macro_f1", "accuracy")}
                   for key, _ in METRIC_ROWS} for g, r in by_graph.items()}
    comparisons: dict[str, Any] = {}
    # G2 − G1:加入抑制是否有幫助(同 seed 配對相減)
    if set(GRAPHS) <= set(by_graph):
        comparisons[INHIBITION] = {key: paired_delta(f1_list(by_graph["G2"]["final"][key]),
                                                     f1_list(by_graph["G1"]["final"][key]))
                                   for key, _ in METRIC_ROWS if key != "lda_to_svm"}
    # SupCon − distance:加入監督式目標是否有幫助
    for graph, result in by_graph.items():
        comparisons[f"Fly A 目標（SupCon − distance），{graph}"] = {
            target: paired_delta(f1_list(result["final"][f"fly_a_distance_supcon_to_{target}"]),
                                 f1_list(result["final"][f"fly_a_distance_to_{target}"]))
            for target in ("svm", "fly_b")}
    return {"summary": summary, "comparisons": comparisons}


def markdown(results: dict[str, Any]) -> str:
    # 產生 report.md:Markdown 表格(組合 × 圖、差異、選定的設定、距離 stress)
    graphs = list(results["by_graph"])
    lines = [f"# T = {results['settings']['steps']}：Fly A / Fly B（validation）", "",
             f"資料 {VERSION}（合成資料，自動品質檢查通過、未經人工複核）。Seeds {', '.join(map(str, tr.SEEDS))}；"
             "數值為 validation Macro-F1 平均 ± 樣本標準差。test 未讀取。", "",
             "| 組合 | " + " | ".join(graphs) + " |", "|---|" + "---:|" * len(graphs)]
    for key, label in METRIC_ROWS:
        cells = [f"{results['summary'][g][key]['macro_f1']['mean']:.4f} ± "
                 f"{results['summary'][g][key]['macro_f1']['sample_std']:.4f}" for g in graphs]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## 差異（三個 seed 同號且 |平均| ≥ 0.02 才算一致）", "",
              "| 比較 | 組合 | 平均 Δ | 各 seed | 判讀 |", "|---|---|---:|---|---|"]
    labels = dict(METRIC_ROWS) | {"svm": "→ SVM", "fly_b": "→ Fly B"}
    for comparison, block in results["comparisons"].items():
        for key, value in block.items():
            seeds = ", ".join(f"{x:+.4f}" for x in value["per_seed"])
            lines.append(f"| {comparison} | {labels[key]} | {value['mean']:+.4f} | {seeds} | "
                         f"{'一致' if value['consistent'] else '不明確'} |")
    lines += ["", "## 交叉驗證選出的設定", "", "| 圖 | 項目 | 學習率 | 最終 epoch |", "|---|---|---:|---:|"]
    for graph in graphs:
        result = results["by_graph"][graph]
        for part, prefix in (("fly_a", "Fly A "), ("fly_b", "Fly B on ")):
            for key, rate in result["chosen_learning_rate"][part].items():
                lines.append(f"| {graph} | {prefix}{key} | {rate} | {result['final_epochs'][part][key]} |")
    lines += ["", "## Fly A validation 距離 stress（越低越能保留距離）", "", "| 圖 | distance | distance+SupCon |",
              "|---|---:|---:|"]
    for graph in graphs:
        final = results["by_graph"][graph]["final"]
        cells = [statistics.fmean(r["validation_distance_stress"] for r in final[f"fly_a_{o}_to_svm"]["by_seed"])
                 for o in tr.OBJECTIVES]
        lines.append(f"| {graph} | {cells[0]:.4f} | {cells[1]:.4f} |")
    return "\n".join(lines) + "\n"


def compare_t() -> None:
    """T = 2 與 T = 4 都完成後,寫出逐 seed 的 T4 − T2。"""

    # T = 2 與 T = 4 都跑完才比較;只跑其中一個就略過
    paths = [RESULTS / f"T{t}" / "results.json" for t in T_VALUES]
    if not all(path.exists() for path in paths):
        return
    # 讀入兩個 T 的 results.json
    t2, t4 = (read_json(path) for path in paths)
    deltas = {}
    for graph in [g for g in t4["by_graph"] if g in t2["by_graph"]]:
        deltas[graph] = {}
        for key, _ in METRIC_ROWS:
            # a = T=2 的三個 seed 分數;b = T=4 的三個 seed 分數;差值 = T4 − T2
            a, b = f1_list(t2["by_graph"][graph]["final"][key]), f1_list(t4["by_graph"][graph]["final"][key])
            deltas[graph][key] = {"t2_mean": statistics.fmean(a), "t4_mean": statistics.fmean(b), **paired_delta(b, a)}
    write_json(RESULTS / "t4_vs_t2.json", {"rule": "three seeds same sign and |mean delta| >= 0.02", "deltas": deltas})
    lines = ["# T = 4 − T = 2（validation Macro-F1）", "", "| 圖 | 組合 | T=2 | T=4 | Δ | 判讀 |",
             "|---|---|---:|---:|---:|---|"]
    names = dict(METRIC_ROWS)
    for graph, block in deltas.items():
        for key, v in block.items():
            lines.append(f"| {graph} | {names[key]} | {v['t2_mean']:.4f} | {v['t4_mean']:.4f} | {v['mean']:+.4f} | "
                         f"{'一致' if v['consistent'] else '不明確'} |")
    (RESULTS / "t4_vs_t2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_steps(steps: int, graphs: list[str], smoke: bool) -> None:
    # smoke 模式輸出到 smoke_T*,不會混進正式結果
    output = new_output_dir(RESULTS / (f"smoke_T{steps}" if smoke else f"T{steps}"))
    started = time.perf_counter()

    # 同時印到螢幕,並附加到 progress.log
    def log(message: str) -> None:
        line = f"[T={steps} {time.perf_counter() - started:7.1f}s] {message}"
        print(line, flush=True)
        with (output / "progress.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    # checkpoints:各模型檔的雜湊紀錄,會寫進 results.json
    checkpoints: dict[str, dict[str, str]] = {}

    # 訓練完一個模型就存檔,並記錄檔案雜湊與權重雜湊
    def save(relative: str, model: torch.nn.Module, metadata: dict[str, Any]) -> None:
        checkpoints[relative] = tr.write_checkpoint(output / "checkpoints" / relative, model, metadata)

    # sort_by_id=True:依 id 排序,每次的資料順序都固定
    train = load_split("train", sort_by_id=True)
    validation = load_split("validation", sort_by_id=True)
    # 打包成 dict,傳給 run_graph
    data = {"xtr": train.x, "ytr": tr.label_tensor(train.labels), "labels_tr": train.labels,
            "folds": tr.grouped_stratified_folds(train.family_ids, train.labels),
            "xval": validation.x, "labels_val": validation.labels, "save": save}
    # smoke 模式只訓練 2 個 epoch,用來檢查流程能不能跑完,不是正式結果
    max_epochs = 2 if smoke else tr.MAX_EPOCHS
    # 對每張圖(G1、G2)執行完整的調參與訓練
    by_graph = {name: run_graph(name, load_graph(name, steps), data, max_epochs, log) for name in graphs}
    # results.json:資料集雜湊、設定值、各圖結果、統計分析、模型檔雜湊、耗時
    results = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "smoke_only_not_a_result" if smoke else "validation_complete",
        "dataset_version": VERSION, "dataset_sha256": source_sha256(),
        "split_counts": {"train": 700, "validation": 150, "test": 0},
        "fold_sizes": {str(f): data["folds"].count(f) for f in range(tr.FOLDS)},
        "settings": {"steps": steps, "objectives": list(tr.OBJECTIVES), "supcon_lambda": tr.SUPCON_LAMBDA,
                     "supcon_temperature": tr.SUPCON_TEMPERATURE, "learning_rates": list(tr.LEARNING_RATES),
                     "max_epochs": max_epochs, "patience": tr.PATIENCE, "folds": tr.FOLDS, "seeds": list(tr.SEEDS)},
        "by_graph": by_graph,
        **analyse(by_graph),
        "checkpoints": checkpoints,
        "elapsed_seconds": time.perf_counter() - started,
    }
    # 寫出 JSON 與 Markdown 報告
    write_json(output / "results.json", results)
    (output / "report.md").write_text(markdown(results), encoding="utf-8")
    log(f"完成,寫入 {output}")


def main() -> int:
    # 命令列參數:--steps 選 T、--graphs 選圖、--smoke 快速檢查流程
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, nargs="+", choices=T_VALUES, default=list(T_VALUES))
    parser.add_argument("--graphs", nargs="+", choices=GRAPHS, default=list(GRAPHS))
    parser.add_argument("--smoke", action="store_true", help="每次只訓練 2 epoch,檢查流程用,不是結果")
    args = parser.parse_args()
    # T = 2、T = 4 依序執行(也可以開兩個終端機,各跑一個 T)
    for steps in args.steps:
        run_steps(steps, args.graphs, args.smoke)
    # 正式執行才做 T4 − T2 的比較
    if not args.smoke:
        compare_t()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
