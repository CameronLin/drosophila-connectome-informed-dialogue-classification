#!/usr/bin/env python3
"""Step 2:選起始點 → 配額 BFS 取 500 個神經元 → 選 32 + 32 輸入 / 輸出點 → 寫出 G1、G2。

G1 與 G2 的節點、邊、輸入 / 輸出點完全相同,差別只在正負號:
  G1 全部 +1;G2 依神經傳導物質(300 興奮 / 200 抑制)。
"""

from __future__ import annotations

import json
from collections import Counter

import pyarrow.parquet as pq

from flycall import subgraph
from flycall.config import DERIVED, SUBGRAPH_DIR, new_output_dir, require, sha256_json, write_json


def main() -> int:
    # 讀取 step1 的產物:全腦邊表,以及各神經元的 ID、傳導物質、細胞類型、正負號
    edges_path = require(DERIVED / "edges.parquet", "step1_build_connectome.py")
    table = pq.read_table(require(DERIVED / "neuron_signs.parquet", "step1_build_connectome.py"))
    bodies = table["body"].to_pylist()
    # 把表格欄位轉成 {神經元 ID: 值} 的字典,方便查詢
    signs = dict(zip(bodies, table["sign"].to_pylist()))
    labels = dict(zip(bodies, table["consensus_nt"].to_pylist()))
    cell_types = dict(zip(bodies, table["cell_type"].to_pylist()))
    # 輸出資料夾不覆寫:已有內容就中止
    new_output_dir(SUBGRAPH_DIR)

    # (1) 起始點:有正負號的神經元中,雜湊排序最小者
    seed = subgraph.select_seed(signs)
    print(f"起始點:{seed}({labels[seed]},類型 {cell_types[seed]})", flush=True)
    # (2) 配額 BFS:從起始點一層層往外,收 300 個興奮 + 200 個抑制神經元
    selected, layers = subgraph.quota_bfs(seed, signs, edges_path)
    for layer in layers:
        print(f"  BFS 第 {layer['depth']} 層:候選 {layer['candidates']:,},"
              f"收 {layer['admitted_excitatory']} 興奮 + {layer['admitted_inhibitory']} 抑制", flush=True)
    # (3) 子圖的邊 = 兩端都在這 500 個神經元內的所有原始有向邊
    nodes = sorted(selected)
    edges = subgraph.induced_edges(edges_path, nodes)
    # (4) 選 32 個輸入點;再選 32 個輸出點(必須能在 2 跳內由輸入點到達)
    inputs = subgraph.select_inputs(nodes)
    outputs, eligible = subgraph.select_outputs(edges, inputs)

    # (5) 兩種正負號版本:G1 全部 +1(沒有抑制);G2 使用真實的神經傳導物質正負號。
    # 節點、邊、輸入 / 輸出點完全相同,差別只有正負號。
    variants = {"G1": {node: 1 for node in nodes}, "G2": {node: signs[node] for node in nodes}}
    graphs = {}
    # 逐一寫出 graph_G1.json、graph_G2.json
    for name, node_signs in variants.items():
        signed = [[node, node_signs[node]] for node in nodes]
        # 子圖定義檔:flycall/graph_core.py 的 load_graph 會讀它
        definition = {
            "node_ids": nodes, "input_node_ids": inputs, "output_node_ids": outputs,
            "edges": [list(edge) for edge in edges], "node_signs": signed,
        }
        (SUBGRAPH_DIR / f"graph_{name}.json").write_text(
            json.dumps(definition, separators=(",", ":")) + "\n", encoding="utf-8")
        # 邊的正負號由來源神經元決定,所以依來源節點統計興奮 / 抑制邊數
        out_edges = Counter(node_signs[source] for source, _, _ in edges)
        graphs[name] = {
            "excitatory_nodes": sum(1 for v in node_signs.values() if v == 1),
            "inhibitory_nodes": sum(1 for v in node_signs.values() if v == -1),
            "excitatory_edges": out_edges.get(1, 0),
            "inhibitory_edges": out_edges.get(-1, 0),
            "node_signs_sha256": sha256_json(signed),
        }
    # selection.json:記錄選取過程與雜湊,verify.py 會與報告的原始結果比對
    selection = {
        "seed": seed,
        "seed_rule": "有正負號的神經元中,BLAKE2b-128(salt FlyCallM12-v1)排序最小者",
        "bfs_layers": layers,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "node_set_sha256": sha256_json(nodes),
        "edge_set_sha256": sha256_json([list(edge) for edge in edges]),
        "input_node_ids": inputs,
        "output_node_ids": outputs,
        "eligible_output_candidates": eligible,
        # 有效邊 = 能在 T 步內把訊號從輸入點帶到輸出點的邊(T = 2 與 T = 4 各算一次)
        "effective_edges": {f"T{t}": subgraph.effective_edge_count(edges, inputs, outputs, t) for t in (2, 4)},
        "graphs": graphs,
    }
    write_json(SUBGRAPH_DIR / "selection.json", selection)
    print(f"子圖:{len(nodes)} 點、{len(edges):,} 邊;能影響輸出的邊 T=2 {selection['effective_edges']['T2']:,}、"
          f"T=4 {selection['effective_edges']['T4']:,}")
    print(f"寫入 {SUBGRAPH_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
