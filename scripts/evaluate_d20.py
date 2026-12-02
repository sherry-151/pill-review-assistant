"""Held-out D20 check: old (10/16 phone-only) vs new (12/2 mix-pi epoch 27) model, pack-level counts.

D was never used for training or weight selection. Each accepted D photo (照片清單.csv, 採用=是) is
checked against its SHA-256, cropped to ROI_v2 [768,432,3840,2160] exactly like the T60 training crops,
and saved as PNG. Both models then predict every crop with the same fixed settings
(conf 0.25, NMS IoU 0.7, imgsz 640, rect=False). A pack is correct only when the predicted count
of every drug equals the 實際擺放 column. The two empty-background checks are reported separately.

Usage: .venv/bin/python scripts/evaluate_d20.py
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT.parent / '1130樹莓派相片'
LIST = PHOTOS / '照片清單.csv'
CROPS = PHOTOS / 'D20_裁切'
ROI = (768, 432, 3840, 2160)
MODELS = {
    'old': ROOT / 'outputs/baseline-20261016-150812-917344/weights/best.pt',
    'new': ROOT / 'outputs/mixpi-rev-20261202-203026/weights/selected.pt',
}
NEW_SHA = 'db4c6a3ec096ea20b9448bb397c2033cfa68b996ce3825438554c708f52cd0bb'
SETTINGS = dict(conf=0.25, iou=0.7, imgsz=640, rect=False, verbose=False)
DRUGS = {'消氣爽': 0, '丙氯陪拉辛': 1, '安離痛': 2, '膠囊': 3}
SHORT = ['消氣爽', '丙氯陪拉辛', '安離痛', '膠囊']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_counts(text):
    counts = [0, 0, 0, 0]
    for name, n in re.findall(r'([^、×（）]+)×(\d+)', text):
        counts[DRUGS[name.strip()]] += int(n)
    return counts


def fmt(counts):
    return '、'.join(f'{SHORT[i]}×{n}' for i, n in enumerate(counts) if n) or '（空）'


def main():
    import torch
    from PIL import Image
    from ultralytics import YOLO

    if sha256(MODELS['new']) != NEW_SHA:
        sys.exit('selected.pt does not match the frozen hash.')
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    with open(LIST, encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['場次'] == 'D' and r['採用'] == '是']
    CROPS.mkdir(exist_ok=True)
    items = []
    for r in rows:
        original = PHOTOS / r['路徑']
        if sha256(original) != r['SHA256']:
            sys.exit(f'SHA-256 mismatch: {original}')
        crop = CROPS / f"{r['包號']}.png"
        if not crop.exists():
            Image.open(original).convert('RGB').crop(ROI).save(crop)
        items.append(dict(pack=r['包號'], kind=r['情境'], original=r['路徑'], original_sha256=r['SHA256'],
                          crop=crop.name, crop_sha256=sha256(crop), truth=parse_counts(r['實際擺放'])))
    with open(CROPS / '裁切清單.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['包號', '情境', '裁切檔', '原檔', '原檔SHA256', '裁切檔SHA256', '實際擺放', '裁切範圍'])
        for it in items:
            w.writerow([it['pack'], it['kind'], it['crop'], it['original'], it['original_sha256'],
                        it['crop_sha256'], fmt(it['truth']), ','.join(map(str, ROI))])

    out = ROOT / 'outputs' / ('d20-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    summary = dict(started=datetime.now().isoformat(timespec='seconds'), device=device, settings=SETTINGS,
                   roi=ROI, models={k: dict(path=str(v.relative_to(ROOT)), sha256=sha256(v)) for k, v in MODELS.items()})
    table = {it['pack']: dict(it) for it in items}
    for key, path in MODELS.items():
        model = YOLO(str(path))
        (out / key).mkdir()
        for it in items:
            r = model.predict(str(CROPS / it['crop']), device=device, **SETTINGS)[0]
            c = Counter(int(x) for x in r.boxes.cls.tolist())
            pred = [c[i] for i in range(4)]
            table[it['pack']][key] = pred
            table[it['pack']][key + '_ok'] = pred == it['truth']
            table[it['pack']][key + '_conf'] = [round(x, 2) for x in r.boxes.conf.tolist()]
            r.save(filename=str(out / key / f"{it['pack']}.jpg"))
    packs = [p for p in table if not p.startswith('D_check')]
    checks = [p for p in table if p.startswith('D_check')]
    for key in MODELS:
        summary[key] = dict(packs_correct=sum(table[p][key + '_ok'] for p in packs), packs=len(packs),
                            empty_checks_correct=sum(table[p][key + '_ok'] for p in checks), empty_checks=len(checks))
    with open(out / 'per_pack.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['包號', '情境', '實際擺放', '舊模型預測', '舊模型全對', '新模型預測', '新模型全對'])
        for p, t in table.items():
            w.writerow([p, t['kind'], fmt(t['truth']), fmt(t['old']), '是' if t['old_ok'] else '否',
                        fmt(t['new']), '是' if t['new_ok'] else '否'])
    summary['per_pack'] = list(table.values())
    summary['finished'] = datetime.now().isoformat(timespec='seconds')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print('Results:', out)
    for key in MODELS:
        s = summary[key]
        print(f"{key}: packs {s['packs_correct']}/{s['packs']}  empty {s['empty_checks_correct']}/{s['empty_checks']}")
    for p, t in table.items():
        print(p, fmt(t['truth']), '| old', fmt(t['old']), 'OK' if t['old_ok'] else 'X',
              '| new', fmt(t['new']), 'OK' if t['new_ok'] else 'X')


if __name__ == '__main__':
    main()
