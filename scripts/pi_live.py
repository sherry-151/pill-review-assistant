"""12/5 樹莓派現場辨識：拍照 → 裁切 → 新模型辨識 → 顯示各藥顆數與秒數 → 存檔。

規則寫在 docs/live-1205-protocol.md（拍攝前已提交 Git）。在 Pi 上執行：

  source ~/pill-inference-venv/bin/activate
  python ~/pill-review-pi/pi_live.py \
      --model ~/pill-review-pi/models/selected.pt \
      --answers ~/pill-review-pi/live1205/實拍清單.csv \
      --lock ~/pill-review-pi/live1205/P-01_a1.json \
      --out ~/pill-review-pi/live1205/run

在 Mac 測流程（不用相機，依序拿資料夾裡的照片當作拍到的照片）：

  .venv/bin/python scripts/pi_live.py ... --fake-camera <照片資料夾>

規則：
  - 模型、答案清單、鎖定檔、程式的 SHA-256 寫進 session_meta.json；續拍時不一致就拒絕。
  - 每次拍攝都存新檔 <編號>_a<n>.jpg，絕不覆蓋。
  - 重拍只限「對焦失敗、畫面明顯模糊」或「程式錯誤沒有產生結果」，原因必選；辨識錯誤不能重拍。
  - 計時：按下 Enter 拍照到結果印在螢幕上。啟動與預熱 3 次另記。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROI = (768, 432, 3840, 2160)
SETTINGS = dict(conf=0.25, iou=0.7, imgsz=640, rect=False, verbose=False, device='cpu')
NEW_MODEL_SHA = 'db4c6a3ec096ea20b9448bb397c2033cfa68b996ce3825438554c708f52cd0bb'
# Answer lists committed before capture: the 12/3 live set and the mixed-drug set.
ANSWERS_SHA = {'beba620c219385563ae007b0562a053f42f7f3cc8a1629acffa2ba1fa20fa3f2': '實拍清單',
               'b4e7502db61cb122f53a47cd55a2237486badd221701e55b4330bf754f089cdf': '混藥清單'}
DRUGS = ['消氣爽', '丙氯陪拉辛', '安離痛', '膠囊']
RETAKE_REASONS = {'1': '對焦失敗、畫面明顯模糊', '2': '程式錯誤沒有產生結果'}
LOG_FIELDS = ['編號', '組別', '嘗試', '檔名', '原圖SHA256', '裁切SHA256', '處方', '實際擺放', '預測', '全對',
              '信心值', '拍照秒', '辨識秒', '總秒數', '狀態', '重拍原因', '時間']


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return dt.datetime.now().isoformat(timespec='seconds')


def parse_counts(text: str) -> list[int]:
    counts = [0, 0, 0, 0]
    for name, n in re.findall(r'([^、×（）]+)×(\d+)', text):
        if name.strip() in DRUGS:  # 外來藥 F1、F2 不在模型類別內，不計入
            counts[DRUGS.index(name.strip())] += int(n)
    return counts


def fmt(counts) -> str:
    return '、'.join(f'{DRUGS[i]}×{n}' for i, n in enumerate(counts) if n) or '（空）'


def ask(prompt: str, allowed: dict[str, str]) -> str:
    while True:
        answer = input(prompt).strip().lower()
        if answer in allowed:
            return allowed[answer]
        print('   看不懂這個輸入，請重新輸入。')


def lock_args(path: Path) -> tuple[list[str], dict]:
    m = json.loads(path.read_text())
    lens, shutter, gain = float(m['LensPosition']), int(m['ExposureTime']), float(m['AnalogueGain'])
    r, b = (float(x) for x in m['ColourGains'])
    args = ['--autofocus-mode', 'manual', '--lens-position', f'{lens:.3f}', '--shutter', str(shutter),
            '--gain', f'{gain:.3f}', '--awbgains', f'{r:.4f},{b:.4f}']
    return args, dict(source=str(path), source_sha256=sha256(path), LensPosition=lens, ExposureTime=shutter,
                      AnalogueGain=gain, ColourGains=[r, b])


class Camera:
    """Same capture command and locked settings as the 11/30 D and T sessions."""

    def __init__(self, extra: list[str], fake_dir: Path | None):
        self.extra = extra
        self.fake = sorted(p for p in fake_dir.iterdir() if p.suffix.lower() == '.jpg') if fake_dir else None

    def capture(self, out: Path) -> None:
        if self.fake is not None:
            if not self.fake:
                raise RuntimeError('假相機沒有照片了')
            shutil.copyfile(self.fake.pop(0), out)
            return
        cmd = ['rpicam-still', '-n', '-t', '1500', '--width', '4608', '--height', '2592', '-q', '95',
               '--metadata', str(out.with_suffix('.json')), '--metadata-format', 'json', '-o', str(out), *self.extra]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not out.exists() or out.stat().st_size < 100_000:
            print('\n!!! 相機拍攝失敗：\n' + (res.stderr or '')[-1500:])
            raise RuntimeError('capture failed')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--answers', required=True, help='實拍清單.csv（拍攝前寫定的答案）')
    ap.add_argument('--lock', help='11/30 場次用的鎖定檔 P-01_a1.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--fake-camera', type=Path, help='只在 Mac 測流程用：依序拿這個資料夾的 jpg 當照片')
    args = ap.parse_args()

    model_path, answers_path = Path(args.model).expanduser(), Path(args.answers).expanduser()
    if sha256(model_path) != NEW_MODEL_SHA:
        sys.exit('模型雜湊和凍結的 selected.pt 不同，已停止。')
    answers_sha = sha256(answers_path)
    if answers_sha not in ANSWERS_SHA:
        sys.exit('答案清單和拍攝前提交的版本不同，已停止。')
    if args.fake_camera:
        extra, lock_info = [], dict(fake_camera=str(args.fake_camera))
    else:
        if not args.lock:
            sys.exit('請給 --lock（11/30 用的鎖定檔），相機設定才會和訓練照片相同。')
        extra, lock_info = lock_args(Path(args.lock).expanduser())
    with open(answers_path, encoding='utf-8-sig') as f:
        items = list(csv.DictReader(f))
    # 混藥清單有「處方」欄：改成和處方比對，不符就警示。
    prescription_mode = '處方' in items[0]

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(model_sha256=NEW_MODEL_SHA, answers_sha256=answers_sha,
                       script_sha256=sha256(__file__), camera=lock_info, settings=SETTINGS, roi=list(ROI))
    meta_path = out / 'session_meta.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if meta and {k: meta.get(k) for k in fingerprint} != fingerprint:
        sys.exit('這個資料夾之前用的模型、清單、程式或相機設定和這次不同，拒絕續拍。請先告訴 Claude。')

    print('載入模型與預熱中…')
    t_start = time.perf_counter()
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    blank = np.full((ROI[3] - ROI[1], ROI[2] - ROI[0], 3), 200, dtype=np.uint8)
    for _ in range(3):
        model.predict(blank, **SETTINGS)
    startup = round(time.perf_counter() - t_start, 2)
    print(f'準備好了：啟動＋預熱 3 次共 {startup} 秒（不計入每張秒數）')

    if meta:
        meta.setdefault('resumed', []).append(dict(time=now(), startup_seconds=startup))
    else:
        try:
            version = subprocess.run(['rpicam-still', '--version'], capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            version = None
        import platform
        import torch
        import ultralytics
        meta = dict(fingerprint, started=now(), startup_seconds=startup, rpicam_version=version,
                    python=platform.python_version(), machine=platform.machine(), torch=torch.__version__,
                    ultralytics=ultralytics.__version__, camera_args=extra)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    log_path = out / 'live_log.csv'
    new_log = not log_path.exists()
    log = open(log_path, 'a', newline='', encoding='utf-8-sig' if new_log else 'utf-8')
    writer = csv.DictWriter(log, fieldnames=LOG_FIELDS)
    if new_log:
        writer.writeheader()
    done = {}
    if not new_log:
        with open(log_path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['狀態'] == '採用':
                    done[r['編號']] = r
    camera = Camera(extra, args.fake_camera)

    def shoot(item: dict) -> None:
        truth = parse_counts(item['實際擺放'])
        target = parse_counts(item['處方']) if prescription_mode else truth
        while True:
            taken = [int(m.group(1)) for p in out.iterdir()
                     if (m := re.fullmatch(re.escape(item['編號']) + r'_a(\d+)\.jpg', p.name))]
            n = max(taken, default=0) + 1
            photo = out / f"{item['編號']}_a{n}.jpg"
            t0 = time.perf_counter()
            try:
                camera.capture(photo)
            except RuntimeError:
                if ask('   r＝再試一次　p＝暫停 > ', {'r': 'r', 'p': 'p'}) == 'p':
                    sys.exit('已暫停。下次輸入同一指令會從還沒採用的照片繼續。')
                continue
            t1 = time.perf_counter()
            crop = Image.open(photo).convert('RGB').crop(ROI)
            result = model.predict(np.asarray(crop)[:, :, ::-1], **SETTINGS)[0]
            classes = [int(c) for c in result.boxes.cls.tolist()]
            predicted = [classes.count(i) for i in range(4)]
            ok = predicted == target
            t2 = time.perf_counter()
            print(f"\n   辨識結果：{fmt(predicted)}")
            if prescription_mode:
                print(f"   處方　　：{fmt(target)}")
                verdict = '✅ 符合處方' if ok else '⚠️  與處方不符（警示）'
            else:
                print(f"   實際擺放：{fmt(truth)}")
                verdict = '✅ 全對' if ok else '❌ 不符'
            print(f"   {verdict}　總共 {t2 - t0:.2f} 秒（拍照 {t1 - t0:.2f}、辨識 {t2 - t1:.2f}）")
            t_shown = time.perf_counter()
            crop_path = photo.with_name(photo.stem + '_crop.png')
            crop.save(crop_path)
            result.save(filename=str(photo.with_name(photo.stem + '_pred.jpg')))
            row = {'編號': item['編號'], '組別': item['組別'], '嘗試': n, '檔名': photo.name,
                   '原圖SHA256': sha256(photo), '裁切SHA256': sha256(crop_path),
                   '處方': item.get('處方', ''), '實際擺放': item['實際擺放'],
                   '預測': fmt(predicted), '全對': '是' if ok else '否',
                   '信心值': ' '.join(f'{c:.2f}' for c in result.boxes.conf.tolist()),
                   '拍照秒': f'{t1 - t0:.3f}', '辨識秒': f'{t2 - t1:.3f}', '總秒數': f'{t_shown - t0:.3f}',
                   '時間': now()}
            act = ask('   Enter＝採用、下一張　r＝技術重拍　p＝採用後暫停 > ', {'': 'next', 'r': 'retake', 'p': 'pause'})
            if act == 'retake':
                print('   重拍只限：1＝對焦失敗、畫面明顯模糊　2＝程式錯誤沒有產生結果（辨識錯誤不能重拍）')
                reason = ask('   選 1 或 2，c＝取消重拍 > ', {'1': '1', '2': '2', 'c': 'c'})
                if reason != 'c':
                    writer.writerow({**row, '狀態': '重拍', '重拍原因': RETAKE_REASONS[reason]})
                    log.flush()
                    input('   重新擺好後按 Enter 拍攝 > ')
                    continue
            writer.writerow({**row, '狀態': '採用', '重拍原因': ''})
            log.flush()
            done[item['編號']] = {**row, '狀態': '採用'}
            if act == 'pause':
                sys.exit('已暫停。下次輸入同一指令會從還沒採用的照片繼續。')
            return

    for item in items:
        if item['編號'] in done:
            continue
        print(f"\n【{item['編號']}】{item['組別']}－{item['情境']}　請放：{item['實際擺放']}")
        ask('   擺好、手離開畫面後，Enter＝拍照 > ', {'': 'go'})
        shoot(item)

    summary = {}
    for group in dict.fromkeys(i['組別'] for i in items):
        rows = [done[i['編號']] for i in items if i['組別'] == group and i['編號'] in done]
        times = [float(r['總秒數']) for r in rows]
        summary[group] = dict(n=len(rows), correct=sum(r['全對'] == '是' for r in rows),
                              median_seconds=round(statistics.median(times), 2) if times else None,
                              max_seconds=round(max(times), 2) if times else None)
    meta['finished'] = now()
    meta['summary'] = summary
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print('\n===== 完成 =====')
    for group, s in summary.items():
        label = f"符合處方 {s['correct']}/{s['n']}（不符＝警示）" if prescription_mode else f"全對 {s['correct']}/{s['n']}"
        print(f"{group} {s['n']} 張：{label}，每張中位數 {s['median_seconds']} 秒、最慢 {s['max_seconds']} 秒")
    print(f'啟動＋預熱：{startup} 秒。照片與紀錄在 {out}')


if __name__ == '__main__':
    main()
