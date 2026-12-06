"""Lab05 synthetic video evaluation (no physical camera). Place in ~/Lab05/src/."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS, EVENT_SECONDS = 320, 240, 20, 3
ROI = 0.65
SIDE = int(min(WIDTH, HEIGHT) * ROI)
X0, Y0 = (WIDTH - SIDE) // 2, (HEIGHT - SIDE) // 2


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def unknown_texture(rng, kind):
    # Artificial non-sign inputs; not a representative real-world OOD dataset.
    y, x = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    base = rng.integers(50, 200, size=3).astype(np.float32)
    if kind % 4 == 0:
        texture = np.zeros((SIDE, SIDE), np.float32)
    elif kind % 4 == 1:
        texture = 22 * np.sin(x / rng.uniform(7, 22) + rng.uniform(0, 6))
    elif kind % 4 == 2:
        texture = (x + y - SIDE) * 0.23
    else:
        texture = cv2.resize(rng.normal(0, 18, (8, 8)).astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
    noise = rng.normal(0, 2, (SIDE, SIDE, 1))
    return np.clip(base + texture[..., None] + noise, 0, 255).astype(np.uint8)


def generate(root, ds):
    bundle = root / 'bundles' / ds
    contract = read_json(bundle / 'contract.json')
    names = contract['output']['class_names']
    with (bundle / 'samples.csv').open(encoding='utf-8') as f:
        manifest = list(csv.DictReader(f))
    by_split = {}
    for split in ('val', 'test'):
        by_class = {}
        for r in manifest:
            if r['split'] == split:
                idx = int(r['label'])  # manifest stores the model index
                if not 0 <= idx < len(names):
                    raise ValueError('Invalid model index in manifest')
                by_class.setdefault(idx, []).append(r)
        by_split[split] = by_class
    common = sorted(set(by_split['val']) & set(by_split['test']))
    if len(common) < 20:
        raise ValueError('Need at least 20 shared model classes for this protocol')
    classes = random.Random(42).sample(common, 20)
    folder = root / 'videos' / ds
    folder.mkdir(parents=True, exist_ok=True)
    output_files = [folder / f'{role}{suffix}' for role in ('dev', 'eval') for suffix in ('.avi', '_events.csv', '_sources.json')]
    if any(p.exists() for p in output_files):
        raise FileExistsError(f'Existing clips/annotations in {folder}; preserve them and do not regenerate after evaluation.')
    used_hashes = set()
    used_groups = set()
    for role, split, seed in [('dev', 'val', 42), ('eval', 'test', 43)]:
        rnd = random.Random(seed)
        rng = np.random.default_rng(seed)
        order = list(classes)
        rnd.shuffle(order)
        events = []
        for j, idx in enumerate(order):
            candidates = sorted(by_split[split][idx], key=lambda r: r['path'])
            candidates = [r for r in candidates if r['sha256'] not in used_hashes and (not r.get('group') or r['group'] not in used_groups)]
            if not candidates:
                raise RuntimeError(f'No independent sample for {split} class {idx}')
            r = rnd.choice(candidates)
            path = bundle / r['path']
            if sha(path) != r['sha256']:
                raise ValueError(f'Image hash mismatch: {path}')
            used_hashes.add(r['sha256'])
            if r.get('group'):
                used_groups.add(r['group'])
            with Image.open(path) as im:
                crop = np.array(im.convert('RGB').resize((SIDE, SIDE), Image.Resampling.BILINEAR))
            events.append((str(idx), crop, {'path': r['path'], 'split': split, 'sha256': r['sha256'], 'group': r.get('group'), 'class_name': str(names[idx])}))
            if j % 2 == 0:
                events.append(('UNKNOWN', unknown_texture(rng, j // 2), {'type': 'synthetic_texture', 'seed': seed, 'texture_id': j // 2}))
        # Actual video contains no ground-truth overlay inside the ROI.
        video_path = folder / f'{role}.avi'
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'MJPG'), FPS, (WIDTH, HEIGHT))
        if not writer.isOpened():
            raise RuntimeError('MJPG video writer unavailable')
        annotations, provenance = [], []
        try:
            for i, (label, crop, source) in enumerate(events):
                frame = np.full((HEIGHT, WIDTH, 3), 96, np.uint8)
                frame[Y0:Y0+SIDE, X0:X0+SIDE] = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                cv2.putText(frame, f'{ds.upper()} {role} | event {i+1:02d}', (7, 25), cv2.FONT_HERSHEY_SIMPLEX, .46, (230, 230, 230), 1)
                for _ in range(FPS * EVENT_SECONDS):
                    writer.write(frame)
                annotation = {'event_id': i+1, 'start_ms': i*EVENT_SECONDS*1000, 'end_ms': (i+1)*EVENT_SECONDS*1000, 'label_index': label}
                annotations.append(annotation)
                provenance.append({**annotation, **source})
        finally:
            writer.release()
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .01:
                raise RuntimeError('Video unreadable or incorrect FPS')
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (HEIGHT, WIDTH):
                    raise RuntimeError('Unexpected video frame size')
                count += 1
        finally:
            cap.release()
        if count != len(events) * FPS * EVENT_SECONDS:
            raise RuntimeError(f'Unexpected frame count {count}')
        with (folder / f'{role}_events.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['event_id','start_ms','end_ms','label_index'])
            w.writeheader(); w.writerows(annotations)
        info = {'dataset': ds, 'role': role, 'source_type': 'synthetic_from_dataset_crops', 'split': split, 'seed': seed, 'width': WIDTH, 'height': HEIGHT, 'fps': FPS, 'roi_fraction': ROI, 'event_seconds': EVENT_SECONDS, 'known_events': 20, 'unknown_events': 10, 'frames': count, 'media_duration_s': count / FPS, 'video_sha256': sha(video_path), 'events': provenance, 'limitations': 'Static crop repeated across frames, synthetic textures for UNKNOWN, MJPG compression; no physical camera or real-scene claim.'}
        (folder / f'{role}_sources.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(f'{role}: 20 KNOWN + 10 UNKNOWN, {count} frames, {count/FPS:.1f}s media; {video_path}')


def locked(root, ds):
    out = root / 'outputs' / 'edge'
    d = read_json(out / f'{ds}_decision_lock.json')
    m = read_json(out / 'locked.json')[ds]
    if (d['variant'], d['threads']) != (m['variant'], m['threads']):
        raise ValueError('Decision lock does not match model lock')
    if d['roi_fraction'] != ROI:
        raise ValueError('Decision lock ROI differs from generated clips')
    return out, d


def evaluate(root, ds):
    import edge
    out, d = locked(root, ds)
    folder = root / 'videos' / ds
    if (out / f'{ds}_decision_test.json').exists():
        raise FileExistsError('Independent evaluation already measured; preserve existing results.')
    print('Locked decision:', d['threshold'], d['consecutive'])
    edge.video(root, out, ds, str(folder / 'eval.avi'), d['threshold'], d['consecutive'], d['roi_fraction'], 0, False, True, 'eval')
    edge.events(out, ds, 'eval', str(folder / 'eval_events.csv'))


def endurance(root, ds, seconds):
    import edge
    out, d = locked(root, ds)
    if not (out / f'{ds}_decision_test.json').exists():
        raise RuntimeError('Run independent evaluation first')
    source = root / 'videos' / ds / 'dev.avi'  # use dev for repeated load, never retune
    original = cv2.VideoCapture
    class LoopCapture:
        def __init__(self, path):
            self.path = path; self.cap = original(path); self.loops = 0
        def isOpened(self): return self.cap.isOpened()
        def get(self, prop): return self.cap.get(prop)
        def read(self):
            ok, frame = self.cap.read()
            if not ok:
                self.cap.release(); self.cap = original(self.path); self.loops += 1
                ok, frame = self.cap.read()
                if not ok:
                    raise RuntimeError('Cannot restart endurance video')
            return ok, frame
        def release(self): self.cap.release()
    instances = []
    def factory(path):
        obj = LoopCapture(path); instances.append(obj); return obj
    cv2.VideoCapture = factory
    try:
        # Use existing stage measurements, but loop input until WALL clock elapsed.
        # No recording: avoids huge output and measures processing rather than encoder load.
        edge.video(root, out, ds, str(source), d['threshold'], d['consecutive'], d['roi_fraction'], seconds, False, False, 'endurance')
    finally:
        cv2.VideoCapture = original
        for obj in instances: obj.release()
    p = out / f'{ds}_endurance_summary.json'
    result = read_json(p)
    result['test_type'] = 'looped_saved_video_wall_clock_no_camera'
    result['requested_wall_s'] = seconds
    result['video_restarts'] = sum(obj.loops for obj in instances)
    result['notes'] += ' Repeated development video decoded as fast as possible; timestamps in frame CSV are cumulative media-frame time. Actual wall duration in duration_s; no sensor latency or live camera evaluation.'
    p.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Endurance:', result['duration_s'], 'wall seconds;', result['fps'], 'processed frames/s; loops:', result['video_restarts'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['generate','eval','endurance'])
    p.add_argument('--dataset', choices=['vnts','gtsrb'], default='vnts')
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--seconds', type=float, default=300)
    a = p.parse_args(); root = a.root.resolve()
    if a.seconds <= 0: p.error('--seconds must be positive')
    if a.action == 'generate': generate(root, a.dataset)
    elif a.action == 'eval': evaluate(root, a.dataset)
    else: endurance(root, a.dataset, a.seconds)

if __name__ == '__main__': main()
