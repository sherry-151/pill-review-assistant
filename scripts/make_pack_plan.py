"""產生整包測試的拍攝清單（處方清單＋實際要放的內容），拍攝前就固定。

輸出（v2，2026-11-24 依 Codex 意見修訂；v1 保留不刪）：
  docs/packplan-v2.csv   每列一包，供 Pi 拍攝程式與評估程式讀取
  docs/packplan-v2.json  同內容，另含產生設定、摘要與檔案雜湊

規則（拍攝前凍結，不可看結果再改）：
  - pilot 5 包：只用來跑通流程，不進任何分析
  - dev 20 包：正常 10、已知藥異常 10（少藥 4、多藥 3、錯藥 3），選門檻用
  - test 3 場次 × 22 包：每場次正常 10、已知藥異常 10、外來藥 2
      已知藥異常三場次合計少藥、多藥、錯藥各 10 包
  - 每包同一種藥最多 2 顆（多藥包最多 3 顆），總顆數 1–4
  - 錯藥分兩種，測試集各 5 包：
      wrong_out：一顆換成處方外的已知藥
      wrong_in ：處方內 A、B 錯配（例如 A1+B1 變成 B2），總顆數不變
    測試集的錯藥中，四種已知藥都至少被換出一次
  - 外來藥兩種，每場次各 1 包，不寫進處方清單：
      foreign1：外觀接近的白色錠（實物拍攝前由藥師指定並記錄）
      foreign2：外觀明顯不同的藥（同上）
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

DRUGS = ["drug001", "drug002", "drug003", "drug004"]
TYPE_ZH = {
    "normal": "正常",
    "missing": "少藥",
    "extra": "多藥",
    "wrong_out": "錯藥（換入處方外）",
    "wrong_in": "錯藥（處方內錯配）",
    "foreign1": "外來藥 F1（近似白錠）",
    "foreign2": "外來藥 F2（外觀不同）",
}


def random_rx(rng: random.Random, min_total: int, max_total: int) -> Counter:
    """隨機處方：1–3 種藥、每種 1–2 顆、總顆數落在範圍內。"""
    while True:
        k = rng.randint(1, 3)
        kinds = rng.sample(DRUGS, k)
        rx = Counter({d: rng.randint(1, 2) for d in kinds})
        if min_total <= sum(rx.values()) <= max_total:
            return rx


def make_pack(rng: random.Random, ptype: str) -> tuple[Counter, Counter]:
    if ptype == "normal":
        rx = random_rx(rng, 1, 4)
        return rx, Counter(rx)
    if ptype == "missing":
        rx = random_rx(rng, 2, 4)
        actual = Counter(rx)
        actual[rng.choice(sorted(rx))] -= 1
        return rx, +actual
    if ptype == "extra":
        rx = random_rx(rng, 1, 3)
        actual = Counter(rx)
        actual[rng.choice(sorted(rx))] += 1
        return rx, actual
    if ptype == "wrong_out":
        while True:
            rx = random_rx(rng, 1, 4)
            others = [d for d in DRUGS if d not in rx]
            if others:
                break
        actual = Counter(rx)
        actual[rng.choice(sorted(rx))] -= 1
        actual[rng.choice(others)] += 1
        return rx, +actual
    if ptype == "wrong_in":
        while True:
            rx = random_rx(rng, 2, 4)
            if len(rx) >= 2:
                break
        a, b = rng.sample(sorted(rx), 2)
        actual = Counter(rx)
        actual[a] -= 1
        actual[b] += 1
        return rx, +actual
    if ptype in ("foreign1", "foreign2"):
        rx = random_rx(rng, 1, 3)
        actual = Counter(rx)
        actual[ptype] += 1
        return rx, actual
    raise ValueError(ptype)


def fmt(c: Counter) -> str:
    order = DRUGS + ["foreign1", "foreign2"]
    return ";".join(f"{d}:{c[d]}" for d in order if c.get(d, 0) > 0)


def swapped_out(rx: str, actual: str) -> set[str]:
    r = dict((d, int(n)) for d, n in (x.split(":") for x in rx.split(";")))
    a = dict((d, int(n)) for d, n in (x.split(":") for x in actual.split(";")))
    return {d for d in r if a.get(d, 0) < r[d]}


def build(seed: int) -> list[dict]:
    rng = random.Random(seed)
    W, I = "wrong_out", "wrong_in"
    base = ["normal"] * 10
    groups = [
        ("pilot", "P", ["normal", "normal", "missing", "extra", W]),
        ("dev", "D", base + ["missing"] * 4 + ["extra"] * 3 + [W, W, I]),
        ("test", "T1", base + ["missing"] * 4 + ["extra"] * 3 + [W, W, I] + ["foreign1", "foreign2"]),
        ("test", "T2", base + ["missing"] * 3 + ["extra"] * 4 + [W, I, I] + ["foreign1", "foreign2"]),
        ("test", "T3", base + ["missing"] * 3 + ["extra"] * 3 + [W, W, I, I] + ["foreign1", "foreign2"]),
    ]
    # 覆蓋條件在看任何結果前就定好：測試集錯藥要讓四種已知藥都至少被換出一次。
    # 不符合就用同一個 rng 繼續往下抽，結果仍由 seed 唯一決定。
    for attempt in range(1, 1000):
        rows = []
        for set_name, session, types in groups:
            types = list(types)
            rng.shuffle(types)
            for i, ptype in enumerate(types, start=1):
                rx, actual = make_pack(rng, ptype)
                rows.append(
                    {
                        "pack_id": f"{session}-{i:02d}",
                        "set": set_name,
                        "session": session,
                        "order": i,
                        "type": ptype,
                        "type_zh": TYPE_ZH[ptype],
                        "prescription": fmt(rx),
                        "actual": fmt(actual),
                        "actual_total": sum(actual.values()),
                    }
                )
        out_drugs = set()
        for r in rows:
            if r["set"] == "test" and r["type"].startswith("wrong"):
                out_drugs |= swapped_out(r["prescription"], r["actual"])
        if out_drugs == set(DRUGS):
            for r in rows:
                r["plan_attempt"] = attempt
            return rows
    raise RuntimeError("找不到符合覆蓋條件的清單")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--out", default="docs/packplan-v2")
    args = ap.parse_args()

    rows = build(args.seed)
    out = Path(args.out)
    if out.with_suffix(".csv").exists():
        raise SystemExit(f"{out}.csv 已存在，拒絕覆寫（清單拍攝前就要凍結）")

    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary: dict = {}
    for r in rows:
        key = f"{r['set']}/{r['session']}"
        summary.setdefault(key, Counter())[r["type"]] += 1
    max_per_drug = Counter()
    for r in rows:
        for item in r["actual"].split(";"):
            d, n = item.split(":")
            max_per_drug[d] = max(max_per_drug[d], int(n))
    meta = {
        "seed": args.seed,
        "rules": __doc__,
        "summary": {k: dict(v) for k, v in summary.items()},
        "max_pills_needed_per_drug": dict(max_per_drug),
        "packs": rows,
    }
    import hashlib

    meta["csv_sha256"] = hashlib.sha256(out.with_suffix(".csv").read_bytes()).hexdigest()
    totals: dict = {}
    for r in rows:
        if r["set"] == "test":
            totals.setdefault(r["type"], Counter())[r["actual_total"]] += 1
    meta["test_pill_count_distribution"] = {k: dict(sorted(v.items())) for k, v in totals.items()}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("summary", "max_pills_needed_per_drug", "test_pill_count_distribution", "csv_sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
