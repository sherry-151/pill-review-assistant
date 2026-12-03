"""Offline comparison for the live Pi photos (docs/live-1205-protocol.md).

Reads the accepted rows of 1205樹莓派實拍/run/live_log.csv, checks every original's SHA-256, re-crops
ROI_v2 from the JPEG and confirms the saved crop has identical pixels, then runs both models on the
crops on the Mac with the same settings (conf 0.25, NMS 0.7, imgsz 640, rect=False, CPU).
The new model is re-run only to check that the Mac matches the Pi; the Pi result is the reported one.

Usage: .venv/bin/python scripts/evaluate_live1205.py
"""
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT.parent / '1205樹莓派實拍' / 'run'
ROI = (768, 432, 3840, 2160)
SETTINGS = dict(conf=0.25, iou=0.7, imgsz=640, rect=False, verbose=False, device='cpu')
MODELS = {
    'old': (ROOT / 'outputs/baseline-20261016-150812-917344/weights/best.pt',
            'd195469586c0511b28c5052735372e609d5003c5923c3fb23ec207d22055a0f4'),
    'new': (ROOT / 'outputs/mixpi-rev-20261202-203026/weights/selected.pt',
            'db4c6a3ec096ea20b9448bb397c2033cfa68b996ce3825438554c708f52cd0bb'),
}
DRUGS = ['消氣爽', '丙氯陪拉辛', '安離痛', '膠囊']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(text):
    counts = [0, 0, 0, 0]
    for name, n in re.findall(r'([^、×（）]+)×(\d+)', text):
        counts[DRUGS.index(name.strip())] += int(n)
    return counts


def fmt(counts):
    return '、'.join(f'{DRUGS[i]}×{n}' for i, n in enumerate(counts) if n) or '（空）'


def main():
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    for key, (path, digest) in MODELS.items():
        if sha256(path) != digest:
            raise SystemExit(f'{key} model hash mismatch')
    with open(RUN / 'live_log.csv', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['狀態'] == '採用']
    for r in rows:
        photo, crop = RUN / r['檔名'], RUN / r['檔名'].replace('.jpg', '_crop.png')
        if sha256(photo) != r['原圖SHA256'] or sha256(crop) != r['裁切SHA256']:
            raise SystemExit(f"hash mismatch: {r['檔名']}")
        recrop = np.asarray(Image.open(photo).convert('RGB').crop(ROI))
        if not np.array_equal(recrop, np.asarray(Image.open(crop).convert('RGB'))):
            raise SystemExit(f"crop pixels differ: {r['檔名']}")

    out = ROOT / 'outputs' / ('live1205-offline-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    table = []
    models = {k: YOLO(str(p)) for k, (p, _) in MODELS.items()}
    for r in rows:
        crop = RUN / r['檔名'].replace('.jpg', '_crop.png')
        truth = parse(r['實際擺放'])
        item = dict(id=r['編號'], group=r['組別'], truth=fmt(truth), pi_new=r['預測'], pi_ok=r['全對'] == '是',
                    pi_conf=r['信心值'], seconds=float(r['總秒數']))
        for key, model in models.items():
            res = model.predict(str(crop), **SETTINGS)[0]
            c = [int(x) for x in res.boxes.cls.tolist()]
            pred = [c.count(i) for i in range(4)]
            item[f'mac_{key}'] = fmt(pred)
            item[f'mac_{key}_ok'] = pred == truth
            item[f'mac_{key}_conf'] = ' '.join(f'{x:.2f}' for x in res.boxes.conf.tolist())
            if key == 'old':
                res.save(filename=str(out / f"{r['編號']}_old_pred.jpg"))
        item['mac_new_matches_pi'] = item['mac_new'] == item['pi_new'] and item['mac_new_conf'] == item['pi_conf']
        table.append(item)
    summary = {}
    for group in ('主要', '加拍'):
        g = [t for t in table if t['group'] == group]
        secs = sorted(t['seconds'] for t in g)
        summary[group] = dict(n=len(g), new_pi_correct=sum(t['pi_ok'] for t in g),
                              old_mac_correct=sum(t['mac_old_ok'] for t in g),
                              median_seconds=secs[len(secs) // 2] if len(secs) % 2 else round((secs[len(secs) // 2 - 1] + secs[len(secs) // 2]) / 2, 3),
                              max_seconds=max(secs))
    record = dict(run=str(RUN.relative_to(ROOT.parent)), settings=SETTINGS, roi=ROI,
                  models={k: dict(path=str(p.relative_to(ROOT)), sha256=d) for k, (p, d) in MODELS.items()},
                  pi_meta=json.loads((RUN / 'session_meta.json').read_text()), summary=summary,
                  mac_new_matches_pi=all(t['mac_new_matches_pi'] for t in table), per_photo=table)
    (out / 'summary.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    with open(out / 'per_photo.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['編號', '組別', '實際擺放', '新模型（Pi 現場）', '新模型全對', '總秒數', '舊模型（Mac 離線）', '舊模型全對', '舊模型信心值'])
        for t in table:
            w.writerow([t['id'], t['group'], t['truth'], t['pi_new'], '是' if t['pi_ok'] else '否', t['seconds'],
                        t['mac_old'], '是' if t['mac_old_ok'] else '否', t['mac_old_conf']])
    print('Results:', out)
    print(json.dumps(summary, ensure_ascii=False))
    print('Mac new model matches Pi:', record['mac_new_matches_pi'])
    for t in table:
        print(t['id'], t['truth'], '| Pi new', t['pi_new'], t['pi_conf'], '| old', t['mac_old'],
              'OK' if t['mac_old_ok'] else 'X', t['mac_old_conf'])


if __name__ == '__main__':
    main()
