"""起始點選擇、配額 BFS(300 興奮 + 200 抑制)、輸入 / 輸出點選擇。

所有「抽籤」都用固定 salt 的 BLAKE2b 雜湊排序,任何人重跑都得到同一組節點。
"""

from __future__ import annotations

import hashlib
import struct
from collections import deque
from pathlib import Path
from typing import Iterable, Mapping

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

NODE_SALT = b"FlyCallM12-v1"  # 起點與 BFS 同層候選的排序
IO_SALT = "FlyCallM13-IO-v1"  # 輸入 / 輸出點的排序
# 子圖的名額:興奮(+1)300 個、抑制(−1)200 個,共 500 個
QUOTAS = {1: 300, -1: 200}
# BFS 最多往外擴張幾層
MAX_DEPTH = 12
# 輸入點、輸出點各選 32 個
IO_COUNT = 32
OUTPUT_MAX_HOPS = 2  # 輸出點必須能在 2 跳內由輸入點到達(T = 2 與 T = 4 共用同一組)
# 每批讀 2^20(約 100 萬)列
READ_BATCH_ROWS = 1 << 20


def node_priority(node_id: int) -> tuple[bytes, int]:
    # 用 BLAKE2b 雜湊當作「確定性的隨機排序鍵」:同一個 ID 永遠得到同一個值,
    # 看起來隨機、實際上完全可重現。(雜湊, ID)一起排序,連雜湊相同也能分出先後。
    digest = hashlib.blake2b(node_id.to_bytes(8, "little", signed=True), digest_size=16, salt=NODE_SALT).digest()
    return digest, node_id


def io_priority(node_id: int, role: str) -> bytes:
    # 把角色(input / output)放進訊息,讓輸入與輸出各有一套互不相關的排序
    message = role.encode("ascii") + b"\x00" + struct.pack("<q", node_id)
    return hashlib.blake2b(message, digest_size=16, key=IO_SALT.encode("utf-8")).digest()


def select_seed(signs: Mapping[int, int]) -> int:
    """起始點:所有「有正負號」的神經元中,雜湊排序最小者。"""

    # 只考慮有正負號的神經元;雜湊排序最小者就是起始點
    return min((body for body, sign in signs.items() if sign != 0), key=node_priority)


def weak_neighbors(edges_path: Path, frontier: list[int]) -> set[int]:
    """完整掃一次邊表,回傳 frontier 的鄰居(不分方向)。"""

    # frontier = 目前這一層的節點
    values = pa.array(frontier, type=pa.int64())
    found: set[int] = set()
    # 邊表太大,分批讀取,而且只讀 source / target 兩欄
    for batch in pq.ParquetFile(edges_path).iter_batches(batch_size=READ_BATCH_ROWS, columns=["source_id", "target_id"]):
        source, target = batch.column(0), batch.column(1)
        # 來源在 frontier 內 → 收它的目標(出邊鄰居)
        found.update(pc.filter(target, pc.is_in(source, value_set=values)).to_pylist())
        # 目標在 frontier 內 → 收它的來源(入邊鄰居)。
        # 兩者合起來 = 不分方向的鄰居,所以子圖是「弱連通」。
        found.update(pc.filter(source, pc.is_in(target, value_set=values)).to_pylist())
    return found


def quota_bfs(seed: int, signs: Mapping[int, int], edges_path: Path) -> tuple[list[int], list[dict[str, int]]]:
    """一層一層往外收神經元,興奮 / 抑制各有名額;沒有正負號或名額已滿者跳過。

    只有被收進來的節點會繼續往外擴張,所以子圖是弱連通的。
    """

    # counts:目前已收的興奮 / 抑制數量(起始點也算一個)
    counts = {1: int(signs[seed] == 1), -1: int(signs[seed] == -1)}
    # selected:已收進子圖;visited:已看過(不論有沒有收);frontier:下一輪要往外擴張的節點
    selected, visited, frontier = [seed], {seed}, [seed]
    layers: list[dict[str, int]] = []

    # 兩種名額都收滿才算完成
    def full() -> bool:
        return all(counts[sign] >= QUOTAS[sign] for sign in QUOTAS)

    # 一層一層往外擴張(BFS)
    depth = 0
    while not full():
        # 名額還沒滿卻沒路可走(或層數用完)→ 中止,不放寬規則
        if not frontier or depth >= MAX_DEPTH:
            raise SystemExit("BFS 在配額收滿前停止;不放寬規則。")
        depth += 1
        # 本層候選 = frontier 的鄰居 − 已看過的節點,依雜湊優先序排序(確定性)
        candidates = sorted(weak_neighbors(edges_path, sorted(frontier)) - visited, key=node_priority)
        # 記錄這一層的統計,之後寫進 selection.json
        stats = {"depth": depth, "frontier": len(frontier), "candidates": len(candidates),
                 "admitted_excitatory": 0, "admitted_inhibitory": 0,
                 "skipped_unsigned": 0, "skipped_quota_full": 0}
        next_frontier: list[int] = []
        # 依序檢查候選;名額收滿就立刻停止
        for node in candidates:
            if full():
                break
            # 不論收不收,都標記為已看過
            visited.add(node)
            sign = signs.get(node, 0)
            # 沒有正負號 → 跳過
            if sign not in (1, -1):
                stats["skipped_unsigned"] += 1
                continue
            # 該符號的名額已滿 → 跳過
            if counts[sign] >= QUOTAS[sign]:
                stats["skipped_quota_full"] += 1
                continue
            # 收進子圖,並讓它成為下一層的擴張起點
            counts[sign] += 1
            selected.append(node)
            next_frontier.append(node)
            stats["admitted_excitatory" if sign == 1 else "admitted_inhibitory"] += 1
        layers.append(stats)
        # 下一層只從「被收進來」的節點往外擴張
        frontier = next_frontier
    return selected, layers


def induced_edges(edges_path: Path, nodes: Iterable[int]) -> list[tuple[int, int, int]]:
    """兩端都在選取節點內的所有原始有向邊。"""

    values = pa.array(sorted(set(nodes)), type=pa.int64())
    rows: list[tuple[int, int, int]] = []
    for batch in pq.ParquetFile(edges_path).iter_batches(batch_size=READ_BATCH_ROWS):
        # 兩端都在選取的節點內,才是子圖的邊
        mask = pc.and_(pc.is_in(batch.column(0), value_set=values), pc.is_in(batch.column(1), value_set=values))
        kept = batch.filter(mask)
        rows.extend(zip(kept.column(0).to_pylist(), kept.column(1).to_pylist(), kept.column(2).to_pylist()))
    # 排序後回傳,確保每次的順序都一樣
    return sorted(rows)


def hops_from(starts: Iterable[int], edges: Iterable[tuple[int, int, int]]) -> dict[int, int]:
    """沿有向邊,從任一起點到各節點的最短跳數。"""

    # 建立鄰接表:來源 → 它能到達的目標集合
    outgoing: dict[int, set[int]] = {}
    for source, target, _ in edges:
        outgoing.setdefault(source, set()).add(target)
    # 所有起點的距離都是 0
    distance = {node: 0 for node in starts}
    queue = deque(sorted(distance))
    # 多起點 BFS:只沿著有向邊的正方向走,第一次到達就是最短跳數
    while queue:
        current = queue.popleft()
        for target in sorted(outgoing.get(current, ())):
            if target not in distance:
                distance[target] = distance[current] + 1
                queue.append(target)
    return distance


def select_inputs(nodes: list[int]) -> list[int]:
    # 依輸入專用的雜湊優先序取前 32 個,再依 ID 排序方便閱讀與重現
    return sorted(sorted(nodes, key=lambda node: (io_priority(node, "input"), node))[:IO_COUNT])


def select_outputs(edges: list[tuple[int, int, int]], inputs: list[int]) -> tuple[list[int], int]:
    """在非輸入點、且 1–2 跳可達的節點中,依雜湊排序取前 32 個。"""

    # 從輸入點出發,算出各節點的最短跳數
    distance = hops_from(inputs, edges)
    # 候選輸出點 = 離輸入點 1~2 跳的節點(0 跳是輸入點本身,所以排除)
    candidates = [node for node, hops in distance.items() if 1 <= hops <= OUTPUT_MAX_HOPS]
    if len(candidates) < IO_COUNT:
        raise SystemExit("可到達的輸出候選不足 32 個。")
    # 依輸出專用的雜湊優先序排序,取前 32 個
    ranked = sorted(candidates, key=lambda node: (io_priority(node, "output"), node))
    return sorted(ranked[:IO_COUNT]), len(candidates)


def effective_edge_count(edges: list[tuple[int, int, int]], inputs: list[int], outputs: list[int], steps: int) -> int:
    """在 T 跳內能把訊號從輸入點帶到輸出點的邊數。"""

    # 各節點離輸入點有幾跳
    from_inputs = hops_from(inputs, edges)
    # 把每條邊反向後,從輸出點做 BFS → 得到「各節點到輸出點還要幾跳」
    to_outputs = hops_from(outputs, [(target, source, weight) for source, target, weight in edges])
    # 邊 s→t 有效的條件:輸入到 s 的跳數 + 1 + t 到輸出的跳數 ≤ T。
    # 也就是這條邊能在 T 步內把訊號從輸入點帶到輸出點。
    return sum(1 for s, t, _ in edges if s in from_inputs and t in to_outputs and from_inputs[s] + 1 + to_outputs[t] <= steps)
