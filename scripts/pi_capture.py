"""樹莓派拍攝程式 v2：照拍攝清單一包一包拍，檔名自動用包號與嘗試編號。

在 Pi 上執行（只用 Python 標準函式庫＋rpicam-still）：
  python3 pi_capture.py --plan packplan-v2.csv --session P                      # 先導：自動對焦／曝光
  python3 pi_capture.py --plan packplan-v2.csv --session D  --lock-from lock.json
  python3 pi_capture.py --plan packplan-v2.csv --session T1 --lock-from lock.json

規則：
  - 除了 P，其他場次一定要給 --lock-from（固定對焦、快門、增益、白平衡），否則拒絕執行。
  - 每次拍攝都存成新檔 <包號>_a<n>.jpg，絕不覆蓋舊檔；只有按「接受」的那一張會記為 accepted。
  - 重拍只限技術問題（模糊、手入鏡、藥品出框、小孩碰到），原因必填；舊檔保留。
  - 每個場次開始和結束各拍一張空背景檢查照（<場次>_check_start / _check_end）。
  - 中途隨時可以暫停，下次輸入同一指令會從還沒「接受」的包繼續。
  - 場次設定（清單、鎖定檔、程式的 SHA-256）寫在 session_meta.json，續拍時不一致就拒絕。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

NAME_ZH = {
    "drug001": "drug001 消氣爽（白色小錠）",
    "drug002": "drug002 丙氯陪拉辛（白色小錠）",
    "drug003": "drug003 安離痛 500",
    "drug004": "drug004 Loperamide 膠囊",
    "foreign1": "外來藥 F1（近似白錠）",
    "foreign2": "外來藥 F2（外觀不同）",
}
LOG_FIELDS = ["pack_id", "attempt_file", "time", "sha256", "meta_sha256", "status", "reason"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def lock_args(meta_path: str | None, session: str) -> tuple[list[str], dict]:
    if not meta_path:
        if session != "P":
            sys.exit("場次 D、T1–T3 一定要給 --lock-from（先導照片選定的鎖定檔），已停止。")
        return ["--autofocus-mode", "auto", "--autofocus-on-capture"], {"mode": "auto"}
    m = json.loads(Path(meta_path).read_text())
    try:
        lens = float(m["LensPosition"])
        shutter = int(m["ExposureTime"])
        gain = float(m["AnalogueGain"])
        r, b = (float(x) for x in m["ColourGains"])
    except (KeyError, ValueError, TypeError) as e:
        sys.exit(f"鎖定檔欄位不完整或格式錯誤：{e}")
    if not (0 <= lens <= 15 and 100 <= shutter <= 1_000_000 and 1 <= gain <= 16 and 0.5 <= r <= 8 and 0.5 <= b <= 8):
        sys.exit(f"鎖定檔數值超出合理範圍：lens={lens} shutter={shutter} gain={gain} awb={r},{b}")
    args = [
        "--autofocus-mode", "manual", "--lens-position", f"{lens:.3f}",
        "--shutter", str(shutter), "--gain", f"{gain:.3f}", "--awbgains", f"{r:.4f},{b:.4f}",
    ]
    info = {"mode": "locked", "source": meta_path, "source_sha256": sha256(Path(meta_path)),
            "LensPosition": lens, "ExposureTime": shutter, "AnalogueGain": gain, "ColourGains": [r, b],
            "DigitalGain_in_source": m.get("DigitalGain")}
    return args, info


def capture(out: Path, extra: list[str]) -> None:
    cmd = [
        "rpicam-still", "-n", "-t", "1500",
        "--width", "4608", "--height", "2592", "-q", "95",
        "--metadata", str(out.with_suffix(".json")), "--metadata-format", "json",
        "-o", str(out), *extra,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out.exists() or out.stat().st_size < 100_000:
        print("\n!!! 相機拍攝失敗，訊息如下：\n" + (res.stderr or "")[-1500:])
        raise RuntimeError("capture failed")


def ask(prompt: str, allowed: dict[str, str]) -> str:
    """只接受指定按鍵；Enter 以空字串表示。打錯就重問。"""
    while True:
        ans = input(prompt).strip().lower()
        if ans in allowed:
            return allowed[ans]
        print("   看不懂這個輸入，請重新輸入。")


def show_contents(actual: str) -> str:
    return "\n".join(f"      {NAME_ZH[d]}  × {n}" for d, n in (x.split(":") for x in actual.split(";")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--session", required=True, help="P、D、T1、T2、T3")
    ap.add_argument("--out", default="capture-v2")
    ap.add_argument("--lock-from", help="選定的先導照片 metadata JSON")
    args = ap.parse_args()

    plan_path = Path(args.plan)
    packs = [r for r in csv.DictReader(plan_path.open(encoding="utf-8")) if r["session"] == args.session]
    if not packs:
        sys.exit(f"清單裡沒有場次 {args.session}")
    extra, lock_info = lock_args(args.lock_from, args.session)

    outdir = Path(args.out) / args.session
    outdir.mkdir(parents=True, exist_ok=True)
    meta_path = outdir / "session_meta.json"
    try:
        version = subprocess.run(["rpicam-still", "--version"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        sys.exit("找不到 rpicam-still，請確認在樹莓派上執行。")
    fingerprint = {
        "session": args.session,
        "plan_sha256": sha256(plan_path),
        "script_sha256": sha256(Path(__file__)),
        "lock": lock_info,
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if {k: old.get(k) for k in fingerprint} != fingerprint:
            sys.exit("這個場次之前用的清單、程式或鎖定檔和這次不同，拒絕續拍。請先告訴 Claude。")
        old.setdefault("resumed_at", []).append(now())
        meta_path.write_text(json.dumps(old, ensure_ascii=False, indent=2))
    else:
        meta_path.write_text(json.dumps({**fingerprint, "started_at": now(), "rpicam_version": version,
                                         "camera_args": extra}, ensure_ascii=False, indent=2))

    log_path = outdir / "capture_log.csv"
    new_log = not log_path.exists()
    log = log_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(log, fieldnames=LOG_FIELDS)
    if new_log:
        writer.writeheader()
        log.flush()

    # 續拍對帳：只有「接受」且檔案存在、雜湊相符的才算完成
    accepted: set[str] = set()
    if not new_log:
        for r in csv.DictReader(log_path.open(encoding="utf-8")):
            if r["status"] == "accepted":
                f = outdir / r["attempt_file"]
                if f.exists() and sha256(f) == r["sha256"]:
                    accepted.add(r["pack_id"])
                else:
                    print(f"   注意：{r['pack_id']} 的接受檔遺失或內容改變，這包要重拍。")
                    accepted.discard(r["pack_id"])

    def record(pack_id: str, f: Path, status: str, reason: str = "") -> None:
        writer.writerow({"pack_id": pack_id, "attempt_file": f.name, "time": now(), "sha256": sha256(f),
                         "meta_sha256": sha256(f.with_suffix(".json")), "status": status, "reason": reason})
        log.flush()

    def pause() -> None:
        print("\n已暫停。請先把藥收進有蓋容器。下次輸入同一指令，會從還沒接受的包繼續。")
        sys.exit(0)

    def shoot(pack_id: str) -> None:
        while True:
            n = len(list(outdir.glob(f"{pack_id}_a*.jpg"))) + 1
            f = outdir / f"{pack_id}_a{n}.jpg"
            try:
                capture(f, extra)
            except RuntimeError:
                if ask("   r＝再試一次　p＝暫停 > ", {"r": "r", "p": "p"}) == "p":
                    pause()
                continue
            print(f"   已拍：{f.name}（{f.stat().st_size // 1024} KB）")
            act = ask("   Enter＝接受、下一包　a＝接受後暫停　r＝技術重拍　x＝不接受並暫停 > ",
                      {"": "next", "a": "accept_pause", "r": "retake", "x": "reject_pause"})
            if act == "retake":
                reason = ""
                while not reason:
                    reason = input("   重拍原因（必填，例如：模糊、手入鏡、小孩碰到）> ").strip()
                record(pack_id, f, "retake", reason)
                if ask("   重新擺好後按 Enter 拍攝，p＝暫停 > ", {"": "go", "p": "p"}) == "p":
                    pause()
                continue
            if act == "reject_pause":
                record(pack_id, f, "not_accepted", "暫停前未驗收")
                pause()
            record(pack_id, f, "accepted")
            accepted.add(pack_id)
            if act == "accept_pause":
                pause()
            return

    ids = [p["pack_id"] for p in packs]
    print(f"\n=== 場次 {args.session}：共 {len(packs)} 包，已接受 {len(accepted & set(ids))} 包 ===")
    print(f"相機設定：{' '.join(extra)}\n")

    start_id = f"{args.session}_check_start"
    if start_id not in accepted:
        if ask("【檢查照】取景框內清空（定位標記保留），Enter＝拍攝　p＝暫停 > ", {"": "go", "p": "p"}) == "p":
            pause()
        shoot(start_id)

    for p in packs:
        if p["pack_id"] in accepted:
            continue
        print(f"\n【{p['pack_id']}】第 {p['order']}/{len(packs)} 包　請放：")
        print(show_contents(p["actual"]))
        print("   放在取景框內、每包重新撒放、不刻意重疊；手和其他東西離開畫面")
        if ask("   擺好並點數後，Enter＝拍攝　p＝暫停 > ", {"": "go", "p": "p"}) == "p":
            pause()
        shoot(p["pack_id"])

    end_id = f"{args.session}_check_end"
    if end_id not in accepted:
        if ask("\n【檢查照】場次結束，取景框內清空，Enter＝拍攝　p＝暫停 > ", {"": "go", "p": "p"}) == "p":
            pause()
        shoot(end_id)

    missing = [i for i in ids + [start_id, end_id] if i not in accepted]
    print(f"\n場次 {args.session} 完成，未接受：{missing or '無'}。照片在 {outdir}/，紀錄在 {log_path}")


if __name__ == "__main__":
    main()
