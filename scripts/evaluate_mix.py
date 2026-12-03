"""Mixed-drug exploration (docs/mix-1203-protocol.md): prescription-count alarms with both models.

A = six existing 11/30 photos with F1/F2 added (never used for training or selection).
B = four live Pi photos in 1205樹莓派實拍/mix (the Pi result is the reported one; the Mac re-run checks it).
Every photo: SHA-256 check, ROI_v2 crop, conf 0.25, NMS 0.7, imgsz 640, rect=False, CPU.
An alarm is any per-drug count that differs from the prescription. All boxes are listed for attribution.

Usage: .venv/bin/python scripts/evaluate_mix.py
"""
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT.parent / '1130樹莓派相片'
MIX = ROOT.parent / '1205樹莓派實拍' / 'mix'
A_PACKS = ['T1-18', 'T2-04', 'T3-09', 'T1-12', 'T2-03', 'T3-03']
ROI = (768, 432, 3840, 2160)
SETTINGS = dict(conf=0.25, iou=0.7, imgsz=640, rect=False, verbose=False, device='cpu')
MODELS = {
    'new': (ROOT / 'outputs/mixpi-rev-20261202-203026/weights/selected.pt',
            'db4c6a3ec096ea20b9448bb397c2033cfa68b996ce3825438554c708f52cd0bb'),
    'old': (ROOT / 'outputs/baseline-20261016-150812-917344/weights/best.pt',
            'd195469586c0511b28c5052735372e609d5003c5923c3fb23ec207d22055a0f4'),
}
DRUGS = ['消氣爽', '丙氯陪拉辛', '安離痛', '膠囊']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(text):
    counts = [0, 0, 0, 0]
    for name, n in re.findall(r'([^、×（）]+)×(\d+)', text):
        if name.strip() in DRUGS:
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
    items = []
    with open(PHOTOS / '照片清單.csv', encoding='utf-8-sig') as f:
        rows = {r['包號']: r for r in csv.DictReader(f) if r['採用'] == '是'}
    for pack in A_PACKS:
        r = rows[pack]
        photo = PHOTOS / r['路徑']
        if sha256(photo) != r['SHA256']:
            raise SystemExit(f'hash mismatch {photo}')
        items.append(dict(set='A', id=pack, photo=photo, prescription=r['處方'], actual=r['實際擺放']))
    with open(MIX / 'live_log.csv', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['狀態'] != '採用':
                continue
            photo = MIX / r['檔名']
            if sha256(photo) != r['原圖SHA256']:
                raise SystemExit(f'hash mismatch {photo}')
            items.append(dict(set='B', id=r['編號'], photo=photo, prescription=r['處方'], actual=r['實際擺放'],
                              pi_pred=r['預測'], pi_conf=r['信心值'], seconds=float(r['總秒數'])))

    out = ROOT / 'outputs' / ('mix-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    models = {k: YOLO(str(p)) for k, (p, _) in MODELS.items()}
    for it in items:
        crop = np.asarray(Image.open(it['photo']).convert('RGB').crop(ROI))[:, :, ::-1].copy()
        target = parse(it['prescription'])
        for key, model in models.items():
            res = model.predict(crop, **SETTINGS)[0]
            cls = [int(c) for c in res.boxes.cls.tolist()]
            pred = [cls.count(i) for i in range(4)]
            it[key] = dict(pred=fmt(pred), alarm=pred != target,
                           boxes=[dict(drug=DRUGS[c], conf=round(p, 2), xyxy=[round(v) for v in b])
                                  for c, p, b in zip(cls, res.boxes.conf.tolist(), res.boxes.xyxy.tolist())])
            res.save(filename=str(out / f"{it['set']}_{it['id']}_{key}.jpg"))
        if it['set'] == 'B':
            it['mac_new_matches_pi'] = (it['new']['pred'] == it['pi_pred'] and
                                        ' '.join(f"{b['conf']:.2f}" for b in it['new']['boxes']) == it['pi_conf'])
        it['photo'] = str(it['photo'].relative_to(ROOT.parent))
    summary = {s: {k: sum(i[k]['alarm'] for i in items if i['set'] == s) for k in MODELS} | {'n': sum(i['set'] == s for i in items)}
               for s in ('A', 'B')}
    (out / 'summary.json').write_text(json.dumps(dict(settings=SETTINGS, roi=ROI, summary=summary, items=items),
                                                 indent=2, ensure_ascii=False) + '\n')
    print('Results:', out)
    print(json.dumps(summary, ensure_ascii=False))
    for it in items:
        print(f"{it['set']} {it['id']} 處方 {it['prescription']} | 實際 {it['actual']}")
        for key in MODELS:
            print(f"   {key}: {it[key]['pred']}  {'警示' if it[key]['alarm'] else '未警示'}  ",
                  ' '.join(f"{b['drug']}{b['conf']}" for b in it[key]['boxes']))
        if it['set'] == 'B':
            print('   Mac new = Pi:', it['mac_new_matches_pi'])


if __name__ == '__main__':
    main()
