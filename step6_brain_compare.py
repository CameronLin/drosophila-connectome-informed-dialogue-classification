#!/usr/bin/env python3
"""Step 6:比較同一張圖上訓練出的 Fly A 與 Fly B(事後分析,不選模型、不讀 test)。

每個比較都附「同一個模型換 seed」的基準,因為只換 seed 權重也會不同。
需要 step5 的最終模型。每個 T 約數分鐘。
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import time
from typing import Any

import numpy as np
import torch

from flycall import brain
from flycall.classical import run_svm
from flycall.config import GRAPHS, RESULTS, T_VALUES, new_output_dir, read_json, require, write_json
from flycall.e5 import load_split
from flycall.graph_core import load_graph, load_trained
from flycall.metrics import LABEL_ORDER, classification_metrics
from flycall.training import OBJECTIVES, SEEDS

# 比較「加強最多的邊」時,取前 10%
TOP_EDGE_FRACTION = 0.10
# 比較「最重要的神經元」時,取前 20 個
TOP_NEURONS = 20


def analyse_pair(graph, fly_a, fly_b, data) -> dict[str, Any]:
    # 分析一對模型(同一張圖、同一個 seed 的 Fly A 與 Fly B):邊的改變、神經元活性、損傷實驗
    xtr, xval, labels_tr, labels_val, ytr = (data[k] for k in ("xtr", "xval", "labels_tr", "labels_val", "ytr"))
    # 兩個模型各自的圖核心(邊強度不同,圖結構相同)
    core_a, core_b = fly_a.graph_core, fly_b.graph_core
    count = len(core_a.node_ids)

    # Fly A 表示 → SVM → validation Macro-F1
    def svm_f1(train_x, val_x) -> float:
        return float(run_svm(train_x.numpy(), labels_tr, val_x.numpy(), labels_val)[1]["macro_f1"])

    # Fly B 的輸出分數 → 預測類別 → validation Macro-F1
    def logits_f1(logits) -> float:
        predictions = [LABEL_ORDER[i] for i in logits.argmax(1).tolist()]
        return float(classification_metrics(labels_val, predictions)["macro_f1"])

    # 不需要梯度:以下全是分析,不再訓練
    with torch.no_grad():
        # (1) 完整(未損傷)狀態下的輸出與基準分數
        ztr, zval = fly_a(xtr), fly_a(xval)
        # 所有 500 個神經元對 700 筆 train 的活性(形狀 700 × 500)
        states_a = brain.node_states(core_a, brain.fly_a_drives(fly_a, xtr)).numpy()
        states_b = brain.node_states(core_b, fly_b.input_adapter(ztr)).numpy()
        # 基準分數(沒有損傷)
        base_a = svm_f1(ztr, zval)
        base_b = logits_f1(fly_b(zval))
        # (2) 逐一損傷:每次關掉一個神經元,看 validation Macro-F1 掉多少
        # drop = 基準分數 − 損傷後分數(越大,代表這個神經元越重要)
        drop_a, drop_b = np.zeros(count), np.zeros(count)
        for node in range(count):
            # 只把第 node 個神經元標記為「關掉」
            mask = torch.zeros(count, dtype=torch.bool)
            mask[node] = True
            drop_a[node] = base_a - svm_f1(brain.fly_a_output(fly_a, xtr, silenced=mask),
                                           brain.fly_a_output(fly_a, xval, silenced=mask))
            drop_b[node] = base_b - logits_f1(brain.fly_b_logits(fly_b, zval, silenced=mask))
        # (3) 拿掉全部抑制邊:邊強度乘 0(抑制邊)或乘 1(興奮邊);G1 沒有抑制邊,所以略過
        inhibition = {}
        if bool((core_a.edge_signs < 0).any()):
            scale = (core_a.edge_signs > 0).to(torch.float32)  # 把所有抑制邊歸零
            inhibition = {
                "fly_a_drop": base_a - svm_f1(brain.fly_a_output(fly_a, xtr, edge_scale=scale),
                                              brain.fly_a_output(fly_a, xval, edge_scale=scale)),
                "fly_b_drop": base_b - logits_f1(brain.fly_b_logits(fly_b, zval, edge_scale=scale)),
            }
    # 回傳這一對模型的分析結果:邊的改變量、類別選擇性 η²、平均活化強度、損傷影響
    return {
        "log_change_a": brain.edge_log_change(core_a, graph), "log_change_b": brain.edge_log_change(core_b, graph),
        "eta_a": brain.eta_squared(states_a, ytr), "eta_b": brain.eta_squared(states_b, ytr),
        "mean_abs_a": np.abs(states_a).mean(axis=0), "mean_abs_b": np.abs(states_b).mean(axis=0),
        "drop_a": drop_a, "drop_b": drop_b, "base_a": base_a, "base_b": base_b, "inhibition_removed": inhibition,
    }


def compare(per_seed, key_a: str, key_b: str, metric) -> dict[str, Any]:
    # A vs B:同一個 seed 下,Fly A 與 Fly B 的相似度
    a_vs_b = [metric(per_seed[s][key_a], per_seed[s][key_b]) for s in SEEDS]
    # 對照基準:同一種模型「只換 seed」的相似度(只換 seed,權重也不會一樣,
    # 所以要有這個基準,才知道 A vs B 的差異是不是真的比隨機差異大)
    pairs = list(itertools.combinations(SEEDS, 2))
    a_seeds = [metric(per_seed[s][key_a], per_seed[t][key_a]) for s, t in pairs]
    b_seeds = [metric(per_seed[s][key_b], per_seed[t][key_b]) for s, t in pairs]
    return {"fly_a_vs_fly_b_same_seed": statistics.fmean(a_vs_b), "fly_a_seed_baseline": statistics.fmean(a_seeds),
            "fly_b_seed_baseline": statistics.fmean(b_seeds),
            "values": {"a_vs_b": a_vs_b, "a_seeds": a_seeds, "b_seeds": b_seeds}}


def summarise(graph, per_seed) -> dict[str, Any]:
    # 把三個 seed 的分析結果,彙整成三大類:邊(edges)、活性(activity)、損傷(lesion)
    core = graph.build_core()
    # 每個神經元的角色:輸入點 / 輸出點 / 內部
    roles = np.array(["internal"] * len(core.node_ids), dtype=object)
    roles[core.input_index.numpy()] = "input"
    roles[core.output_index.numpy()] = "output"
    edge_signs = core.edge_signs.numpy()
    node_signs = np.array(core.node_signs)
    signs = (("excitatory", 1), ("inhibitory", -1))

    # 對三個 seed 取平均,分別回傳 Fly A 與 Fly B 的值
    def both(function) -> dict[str, float]:
        return {"fly_a": statistics.fmean(function(per_seed[s], "a") for s in SEEDS),
                "fly_b": statistics.fmean(function(per_seed[s], "b") for s in SEEDS)}

    # 各項指標;sign=sign 這類寫法是把迴圈變數固定住,避免 lambda 之後讀到錯的值
    out: dict[str, Any] = {
        "edges": {
            "spearman_log_change": compare(per_seed, "log_change_a", "log_change_b", brain.spearman),
            "top10pct_strengthened_jaccard": compare(
                per_seed, "log_change_a", "log_change_b",
                lambda a, b: brain.jaccard(brain.top_set(a, TOP_EDGE_FRACTION), brain.top_set(b, TOP_EDGE_FRACTION))),
            "spread_sd_log_change": both(lambda p, m: float(np.std(p[f"log_change_{m}"]))),
            "mean_log_change_by_edge_sign": {
                label: both(lambda p, m, sign=sign: float(p[f"log_change_{m}"][edge_signs == sign].mean()))
                for label, sign in signs if bool((edge_signs == sign).any())},
        },
        "activity": {
            "spearman_eta_squared_profile": compare(per_seed, "eta_a", "eta_b", brain.spearman),
            "spearman_mean_abs_activity_profile": compare(per_seed, "mean_abs_a", "mean_abs_b", brain.spearman),
            "median_eta_squared": both(lambda p, m: float(np.median(p[f"eta_{m}"]))),
            "neurons_eta_squared_above_0_5": both(lambda p, m: int((p[f"eta_{m}"] > 0.5).sum())),
            "silent_neurons_mean_abs_below_0_01": both(lambda p, m: int((p[f"mean_abs_{m}"] < 0.01).sum())),
        },
        "lesion": {
            "intact_validation_macro_f1": {
                "fly_a_to_svm": statistics.fmean(per_seed[s]["base_a"] for s in SEEDS),
                "fly_a_to_fly_b": statistics.fmean(per_seed[s]["base_b"] for s in SEEDS)},
            "top20_important_jaccard": compare(
                per_seed, "drop_a", "drop_b",
                lambda a, b: brain.jaccard(brain.top_set(a, count=TOP_NEURONS), brain.top_set(b, count=TOP_NEURONS))),
            "spearman_drop_profile": compare(per_seed, "drop_a", "drop_b", brain.spearman),
            "neurons_with_drop_ge_0_02": both(lambda p, m: int((p[f"drop_{m}"] >= 0.02).sum())),
            "mean_drop_by_role": {
                role: both(lambda p, m, role=role: float(p[f"drop_{m}"][roles == role].mean()))
                for role in ("input", "internal", "output")},
            "mean_drop_by_node_sign": {
                label: both(lambda p, m, sign=sign: float(p[f"drop_{m}"][node_signs == sign].mean()))
                for label, sign in signs if bool((node_signs == sign).any())},
        },
    }
    # 只有 G2 有抑制邊,才有「拿掉抑制邊」的結果
    if per_seed[SEEDS[0]]["inhibition_removed"]:
        removed = [per_seed[s]["inhibition_removed"] for s in SEEDS]
        out["lesion"]["remove_all_inhibitory_edges_drop"] = {
            "fly_a": statistics.fmean(r["fly_a_drop"] for r in removed),
            "fly_b": statistics.fmean(r["fly_b_drop"] for r in removed), "by_seed": removed}
    return out


def markdown(summaries: dict[str, Any], steps: int) -> str:
    # 產生 report.md:相似度表、各自特徵表、拿掉抑制邊後的表現變化
    keys = list(summaries)
    head = "| 指標 | " + " | ".join(k.replace("|", " ") for k in keys) + " |"
    sep = "|---|" + "---:|" * len(keys)
    lines = [f"# T = {steps}：Fly A / Fly B 兩個腦的差異（事後分析）", "",
             "活化與 η² 用 700 筆 train；損傷影響用 150 筆 validation；test 未讀取。", "",
             "## 相似度：A vs B（同 seed）／A 換 seed／B 換 seed", "", head, sep]
    for label, section, metric in (
        ("邊的改變量 Spearman ρ", "edges", "spearman_log_change"),
        ("加強最多的前 10% 邊重疊（Jaccard）", "edges", "top10pct_strengthened_jaccard"),
        ("類別選擇性 η² Spearman ρ", "activity", "spearman_eta_squared_profile"),
        ("平均活化強度 Spearman ρ", "activity", "spearman_mean_abs_activity_profile"),
        ("損傷影響 Spearman ρ", "lesion", "spearman_drop_profile"),
        ("最重要 20 個神經元重疊（Jaccard）", "lesion", "top20_important_jaccard"),
    ):
        cells = [f"{v['fly_a_vs_fly_b_same_seed']:.2f}／{v['fly_a_seed_baseline']:.2f}／{v['fly_b_seed_baseline']:.2f}"
                 for v in (summaries[k][section][metric] for k in keys)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## 各自的特徵（三 seed 平均；Fly A／Fly B）", "", head, sep]
    for label, section, metric in (
        ("邊改變量的分散程度（SD）", "edges", "spread_sd_log_change"),
        ("神經元 η² 中位數", "activity", "median_eta_squared"),
        ("η² > 0.5 的神經元數", "activity", "neurons_eta_squared_above_0_5"),
        ("關掉後掉 ≥ 0.02 的神經元數", "lesion", "neurons_with_drop_ge_0_02"),
    ):
        cells = [f"{summaries[k][section][metric]['fly_a']:.3f}／{summaries[k][section][metric]['fly_b']:.3f}"
                 for k in keys]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    signed = [k for k in keys if "remove_all_inhibitory_edges_drop" in summaries[k]["lesion"]]
    if signed:
        lines += ["", "## 拿掉全部抑制邊後掉的 Macro-F1", "", "| 圖 | Fly A → SVM | Fly A → Fly B |", "|---|---:|---:|"]
        for k in signed:
            value = summaries[k]["lesion"]["remove_all_inhibitory_edges_drop"]
            lines.append(f"| {k.replace('|', ' ')} | {value['fly_a']:+.3f} | {value['fly_b']:+.3f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, nargs="+", choices=T_VALUES, default=list(T_VALUES))
    args = parser.parse_args()
    # 資料:train 700 筆(算神經元活性與 η²)、validation 150 筆(算損傷影響)
    train = load_split("train", sort_by_id=True)
    validation = load_split("validation", sort_by_id=True)
    data = {"xtr": train.x, "xval": validation.x, "labels_tr": train.labels, "labels_val": validation.labels,
            "ytr": [LABEL_ORDER.index(label) for label in train.labels]}
    for steps in args.steps:
        run = RESULTS / f"T{steps}"
        # 讀入 step5 的結果:要用它的最終模型,以及它記錄的 validation 分數
        tuning = read_json(require(run / "results.json", f"step5_train.py --steps {steps}"))
        output = new_output_dir(RESULTS / f"brain_T{steps}")
        started = time.perf_counter()
        # checks:重新載入模型後算出的分數,與 step5 記錄的分數的差距(應該是 0)
        summaries, checks = {}, []
        # 逐張圖(G1、G2)、逐種 Fly A 目標、逐個 seed
        for name in [g for g in GRAPHS if g in tuning["by_graph"]]:
            graph = load_graph(name, steps)
            for objective in OBJECTIVES:
                per_seed = {}
                for seed in SEEDS:
                    base = run / "checkpoints" / name
                    # 載入 step5 存下的最終模型:Fly A,以及用它的輸出訓練的 Fly B(同一個 seed)
                    fly_a = load_trained("fly_a", graph, base / f"fly_a_{objective}" / f"seed-{seed}.pt")
                    fly_b = load_trained("fly_b", graph, base / f"fly_b_on_fly_a_{objective}" / f"seed-{seed}.pt")
                    # 分析這一對模型
                    per_seed[seed] = analyse_pair(graph, fly_a, fly_b, data)
                    # 核對:重算的 validation 分數 = step5 記錄的分數
                    final = tuning["by_graph"][name]["final"]
                    for kind, key in (("a", "svm"), ("b", "fly_b")):
                        rows = final[f"fly_a_{objective}_to_{key}"]["by_seed"]
                        expected = next(r for r in rows if r["seed"] == seed)["validation"]["macro_f1"]
                        checks.append(abs(per_seed[seed][f"base_{kind}"] - expected))
                summaries[f"{name}|{objective}"] = summarise(graph, per_seed)
                print(f"[T={steps} {time.perf_counter() - started:5.0f}s] {name} {objective} 完成", flush=True)
        # 有任何差距就提醒(不同機器的浮點運算可能有極小差異)
        if max(checks) > 1e-9:
            print(f"注意:重新載入模型的分數與 step5 紀錄最多差 {max(checks):.2e}", flush=True)
        write_json(output / "results.json", {"steps": steps, "max_reproduction_diff": max(checks),
                                             "summaries": summaries})
        (output / "report.md").write_text(markdown(summaries, steps), encoding="utf-8")
        print(f"寫入 {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
