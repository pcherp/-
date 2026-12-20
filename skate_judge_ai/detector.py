"""Train and evaluate the jump detector on annotated full performances.

Evaluation is leave-one-video-out and event-level: a video is never scored by a
model that saw it during training, and a prediction only counts when it overlaps
a labelled flight window. Frame accuracy on the training videos flatters this
kind of dataset and is not reported as the headline number.
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from video_features import extract_video_features, context_features, event_features, propose_candidates, merge_mask, FEATURE_NAMES
from dataset import list_videos, load_annotations, training_intervals, rotation_labels, deduped_events, jump_core

MODEL_DIR = Path(__file__).parent / 'models'; MODEL_DIR.mkdir(exist_ok=True)
DETECTOR_PATH = MODEL_DIR / 'jump_detector.joblib'
CLASSIFIER_PATH = MODEL_DIR / 'jump_classifier.joblib'
ROTATION_PATH = MODEL_DIR / 'rotation_regressor.joblib'
REPORT_DIR = Path(__file__).parent / 'reports'
SAMPLE_FPS = 8.0
# A ±0.5 s window beats a ±0.25 s one on unseen videos: a jump is a short event
# inside a longer motion, and the wider context is what separates it from strides.
CONTEXT_RADIUS = 3
DEFAULT_THRESHOLD = 0.35
MIN_FLIGHT_SEC = 0.25
MAX_FLIGHT_SEC = 2.4
EDGE_PAD_SEC = (0.25, 0.35)
IOU_MATCH = 0.2
# Revolution labels are hand-counted and scarce; below this a regressor would only
# memorise a handful of episodes, so it is not trained and not reported at all.
MIN_ROTATION_LABELS = 6
MIN_ROTATION_VALUES = 2
MODEL_SIGNATURE = (tuple(FEATURE_NAMES), SAMPLE_FPS, CONTEXT_RADIUS)


def _detector_pipeline():
    return make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=350, max_depth=16, min_samples_leaf=2,
        class_weight='balanced_subsample', n_jobs=-1, random_state=42))


def _rotation_pipeline():
    return make_pipeline(StandardScaler(), RandomForestRegressor(
        n_estimators=250, max_depth=10, min_samples_leaf=2, n_jobs=-1, random_state=23))


def _rotation_features(data):
    """Episode features for every confirmed revolution label of one video."""
    times, feats = data['times'], data['features']
    rows = [event_features(times, feats, start, end) for start, end, _ in data['rotations']]
    counts = [count for _, _, count in data['rotations']]
    return np.asarray(rows), np.asarray(counts, dtype=float)


def _predicted_rotations(model, times, feats, start: float, end: float) -> float:
    # The regressor was trained on trimmed flight windows, so the padded candidate
    # is trimmed the same way before it is scored.
    x = event_features(times, feats, *jump_core(start, end)).reshape(1, -1)
    return round(float(np.clip(model.predict(x)[0], 1.0, 4.5)) * 2) / 2


def _annotate_rotations(events, regressor, times, feats):
    """Attach the preliminary revolution estimate; None keeps the event schema stable."""
    for event in events:
        event['predicted_rotations'] = (_predicted_rotations(regressor, times, feats, event['start_sec'], event['end_sec'])
                                        if regressor is not None else None)
        event['rotation_source'] = 'model_estimate' if regressor is not None else None


def collect_signals(sample_fps: float = SAMPLE_FPS):
    """Extract per-video features and labelled windows once, then reuse them."""
    signals, problems = {}, []
    for item in list_videos():
        ann = load_annotations(item['video_id'])
        jumps, negatives, skipped = training_intervals(ann.get('events', []))
        if not jumps and not negatives:
            problems.append(f"{item['name']}: нет подтверждённых меток (пропущено без класса: {skipped})")
            continue
        try:
            times, feats, meta = extract_video_features(item['path'], sample_fps=sample_fps)
        except Exception as exc:  # surfaced to the UI
            problems.append(f"{item['name']}: {exc}")
            continue
        signals[item['video_id']] = {
            'times': times, 'context': context_features(feats, radius=CONTEXT_RADIUS),
            'features': feats, 'meta': meta, 'jumps': jumps, 'negatives': negatives,
            'rotations': rotation_labels(ann.get('events', [])),
            'ann_events': deduped_events(ann.get('events', [])),
            'skipped': skipped, 'name': item['name'],
        }
    return signals, problems


def _frame_table(times, jumps, negatives):
    labels = np.zeros(len(times), dtype=np.int64)
    for start, end in negatives:
        labels[(times >= start) & (times <= end)] = 0
    for start, end in jumps:
        labels[(times >= start) & (times <= end)] = 1
    return labels


def _training_frames(times, context, jumps, negatives, seed=42, neg_ratio=4, min_neg=100):
    labels = _frame_table(times, jumps, negatives)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    if len(neg) > max(min_neg, len(pos) * neg_ratio):
        neg = np.random.default_rng(seed).choice(neg, max(min_neg, len(pos) * neg_ratio), replace=False)
    idx = np.sort(np.concatenate([pos, neg])) if len(pos) or len(neg) else np.array([], dtype=int)
    return context[idx], labels[idx]


def intervals_from_probs(times, probs, threshold: float):
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1 / SAMPLE_FPS
    intervals = merge_mask(probs >= threshold, max_gap=max(1, int(round(.4 / step))))
    events = []
    for a, b in intervals:
        duration = float(times[b] - times[a] + step)
        if MIN_FLIGHT_SEC <= duration <= MAX_FLIGHT_SEC:
            events.append({
                'start_sec': round(max(0.0, float(times[a]) - EDGE_PAD_SEC[0]), 2),
                'end_sec': round(float(times[b]) + EDGE_PAD_SEC[1], 2),
                'confidence': round(float(probs[a:b + 1].max()), 3), 'source': 'trained_model'})
    return events


def _overlap(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def score_events(truth, predictions, iou_threshold: float = IOU_MATCH):
    """Greedy best-IoU one-to-one matching between labelled flights and detections."""
    pairs = sorted(((iou, i, j) for i, t in enumerate(truth) for j, p in enumerate(predictions)
                    if (iou := _overlap(t, p)) >= iou_threshold), reverse=True)
    taken_t, taken_p, ious = set(), set(), []
    for iou, i, j in pairs:
        if i in taken_t or j in taken_p:
            continue
        taken_t.add(i); taken_p.add(j); ious.append(iou)
    tp, fn, fp = len(taken_t), len(truth) - len(taken_t), len(predictions) - len(taken_p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'true_positives': tp, 'missed': fn, 'false_positives': fp,
            'precision': round(precision, 3), 'recall': round(recall, 3), 'f1': round(f1, 3),
            'mean_iou': round(float(np.mean(ious)), 3) if ious else 0.0}


def _score_rotations(reg, data, events):
    """Absolute errors of the revolution estimate on detections overlapping a confirmed label."""
    errors, exact = [], 0
    for start, end, count in data['rotations']:
        best, best_iou = None, 0.0
        for event in events:
            iou = _overlap((start, end), (event['start_sec'], event['end_sec']))
            if iou > best_iou:
                best, best_iou = event, iou
        if best is None or best_iou < IOU_MATCH:
            continue
        estimate = _predicted_rotations(reg, data['times'], data['features'], best['start_sec'], best['end_sec'])
        errors.append(abs(estimate - count)); exact += int(estimate == count)
    return errors, exact


def leave_one_video_out(signals, threshold: float):
    """Detect every video with a model that never saw it, revolutions included."""
    per_video, rot_per_video = {}, {}
    totals = {'true_positives': 0, 'missed': 0, 'false_positives': 0}
    ious, rot_errors, rot_labels = [], [], 0
    rot_exact = 0
    for held_out, own in signals.items():
        X, y, groups, rot_X, rot_y, rot_groups = [], [], [], [], [], []
        for vid, data in signals.items():
            if vid == held_out:
                continue
            frames, labels = _training_frames(data['times'], data['context'], data['jumps'], data['negatives'])
            if labels.size == 0 or len(np.unique(labels)) < 2:
                continue
            X.append(frames); y.append(labels); groups.extend([vid] * len(frames))
            if data['rotations']:
                rows, counts = _rotation_features(data)
                rot_X.append(rows); rot_y.append(counts); rot_groups.extend([vid] * len(counts))
        if not X:
            continue
        model = _detector_pipeline().fit(np.concatenate(X), np.concatenate(y))
        probs = model.predict_proba(own['context'])[:, 1]
        events = intervals_from_probs(own['times'], probs, threshold)
        truth = [tuple(j) for j in own['jumps']]
        predictions = [(e['start_sec'], e['end_sec']) for e in events]
        result = score_events(truth, predictions)
        per_video[own['name']] = result
        for key in totals:
            totals[key] += result[key]
        ious.extend([result['mean_iou']] * result['true_positives'])
        rot_labels += len(own['rotations'])
        if rot_X and len(np.concatenate(rot_y)) >= MIN_ROTATION_LABELS and len(set(rot_groups)) >= 2 \
                and len(np.unique(np.concatenate(rot_y))) >= MIN_ROTATION_VALUES:
            reg = _rotation_pipeline().fit(np.concatenate(rot_X), np.concatenate(rot_y))
            errors, exact = _score_rotations(reg, own, events)
            if errors:
                rot_errors.extend(errors); rot_exact += exact
                rot_per_video[own['name']] = {'labels': len(own['rotations']), 'scored': len(errors),
                                              'mae': round(float(np.mean(errors)), 2), 'exact': exact}
    if not per_video:
        return {'status': 'not_evaluable', 'reason': 'Нужны помеченные прыжки минимум в двух разных видео.',
                'rotation': {'status': 'insufficient_labels', 'labels': rot_labels}}
    precision = totals['true_positives'] / (totals['true_positives'] + totals['false_positives']) if totals['true_positives'] + totals['false_positives'] else 0.0
    recall = totals['true_positives'] / (totals['true_positives'] + totals['missed']) if totals['true_positives'] + totals['missed'] else 0.0
    if rot_errors:
        rotation = {'status': 'ok', 'labels': rot_labels, 'scored': len(rot_errors),
                    'mae': round(float(np.mean(rot_errors)), 2), 'exact': rot_exact,
                    'exact_rate': round(rot_exact / len(rot_errors), 2), 'per_video': rot_per_video}
    else:
        rotation = {'status': 'insufficient_labels', 'labels': rot_labels,
                    'reason': f'Ручных меток rotation_count: {rot_labels}. Нужно минимум {MIN_ROTATION_LABELS} на 2+ видео, '
                              'и хотя бы один кандидат должен совпасть с помеченным полётом.'}
    return {'status': 'ok', 'videos': len(per_video), 'threshold': threshold, **totals,
            'precision': round(precision, 3), 'recall': round(recall, 3),
            'f1': round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
            'mean_iou': round(float(np.mean(ious)), 3) if ious else 0.0, 'per_video': per_video,
            'rotation': rotation}


def build_training_data(signals):
    X, y, groups, event_X, event_y, event_groups = [], [], [], [], [], []
    rot_X, rot_y, rot_groups, skipped = [], [], [], []
    for vid, data in signals.items():
        frames, labels = _training_frames(data['times'], data['context'], data['jumps'], data['negatives'])
        if labels.size == 0:
            skipped.append(f"{data['name']}: нет помеченных кадров"); continue
        X.append(frames); y.append(labels); groups.extend([vid] * len(frames))
        times, feats = data['times'], data['features']
        for start, end in data['jumps']:
            code = ''
            for ev in data['ann_events']:
                if abs(float(ev.get('start_sec', -1)) - start) < 0.01:
                    code = str(ev.get('jump_code', '')).strip(); break
            if code:
                event_X.append(event_features(times, feats, start, end)); event_y.append(code); event_groups.append(vid)
        rows, counts = _rotation_features(data)
        if len(counts):
            rot_X.append(rows); rot_y.append(counts); rot_groups.extend([vid] * len(counts))
        if data['skipped']:
            skipped.append(f"{data['name']}: {data['skipped']} интервалов без класса не использованы")
    return (np.concatenate(X) if X else np.empty((0, 0)), np.concatenate(y) if y else np.empty(0, dtype=np.int64),
            np.asarray(groups),
            np.asarray(event_X), np.asarray(event_y), np.asarray(event_groups),
            np.concatenate(rot_X) if rot_X else np.empty((0, 0)),
            np.concatenate(rot_y) if rot_y else np.empty(0),
            np.asarray(rot_groups), skipped)


def train_models(threshold: float = DEFAULT_THRESHOLD):
    signals, problems = collect_signals()
    if not signals:
        raise RuntimeError('Нет ни одного видео с подтверждённой разметкой. Отметьте прыжки и участки без прыжков в разделе «Разметка датасета».')
    X, y, groups, EX, ey, eg, RX, ry, rg, skipped = build_training_data(signals)
    if len(X) == 0 or len(np.unique(y)) < 2:
        raise RuntimeError('Недостаточно данных: нужны и помеченные прыжки, и помеченные участки без прыжков.')
    if len(set(groups)) < 2:
        raise RuntimeError('Для честной проверки нужно минимум 2 размеченных видео: обучение и тест должны разделяться по исходным выступлениям. Добавьте ещё одно видео.')
    splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
    tr, te = next(splitter.split(X, y, groups))
    model = _detector_pipeline().fit(X[tr], y[tr])
    joblib.dump({'signature': MODEL_SIGNATURE, 'model': model}, DETECTOR_PATH)
    frame_report = classification_report(y[te], model.predict(X[te]), output_dict=True, zero_division=0)
    metrics = {
        'event_level_holdout_new_videos': leave_one_video_out(signals, threshold),
        'frame_report_seen_videos': frame_report,
        'train_frames': int(len(tr)), 'test_frames': int(len(te)),
        'videos': int(len(set(groups))), 'jump_intervals': int(sum(len(d['jumps']) for d in signals.values())),
        'no_jump_intervals': int(sum(len(d['negatives']) for d in signals.values())),
        'problems': problems, 'skipped': skipped,
    }
    if len(EX) > 0 and len(np.unique(ey)) >= 2:
        split2 = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=17)
        tr2, te2 = next(split2.split(EX, ey, eg))
        cls = make_pipeline(StandardScaler(), ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=1, class_weight='balanced', n_jobs=-1, random_state=17))
        cls.fit(EX[tr2], ey[tr2])
        joblib.dump({'signature': MODEL_SIGNATURE, 'model': cls}, CLASSIFIER_PATH)
        metrics['jump_type_report_seen_videos'] = classification_report(
            ey[te2], cls.predict(EX[te2]), output_dict=True, zero_division=0)
        metrics['jump_type_events'] = int(len(ey))
    rotation_labels_total = int(sum(len(d['rotations']) for d in signals.values()))
    metrics['rotation_labels'] = rotation_labels_total
    if len(ry) >= MIN_ROTATION_LABELS and len(set(rg)) >= 2 and len(np.unique(ry)) >= MIN_ROTATION_VALUES:
        split3 = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=23)
        tr3, te3 = next(split3.split(RX, ry, rg))
        reg = _rotation_pipeline().fit(RX[tr3], ry[tr3])
        joblib.dump({'signature': MODEL_SIGNATURE, 'model': reg}, ROTATION_PATH)
        metrics['rotation_report_seen_videos'] = {
            'mae': round(float(np.mean(np.abs(reg.predict(RX[te3]) - ry[te3]))), 2), 'examples': int(len(ry))}
    else:
        metrics['rotation_status'] = (f'Регрессор оборотов не обучен: подтверждённых меток rotation_count — {rotation_labels_total}. '
                                      f'Нужно минимум {MIN_ROTATION_LABELS} на 2+ видео и хотя бы {MIN_ROTATION_VALUES} разных значения.')
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / 'last_training.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    return metrics


def _load_pipeline(path: Path):
    """Return (model, reason_when_absent). A model trained on other features is rejected."""
    if not path.exists():
        return None, 'Модель ещё не обучена.'
    try:
        payload = joblib.load(path)
    except Exception:
        return None, 'Файл модели повреждён — переобучите модель.'
    if not isinstance(payload, dict) or payload.get('signature') != MODEL_SIGNATURE:
        return None, 'Модель обучена на прежнем наборе признаков и несовместима с текущим — переобучите её.'
    return payload.get('model'), None


def run_detector(path: str, threshold: float = DEFAULT_THRESHOLD):
    times, feats, meta = extract_video_features(path, sample_fps=SAMPLE_FPS)
    model, unavailable = _load_pipeline(DETECTOR_PATH)
    if model is not None:
        regressor, rotation_unavailable = _load_pipeline(ROTATION_PATH)
        probs = model.predict_proba(context_features(feats, radius=CONTEXT_RADIUS))[:, 1]
        events = intervals_from_probs(times, probs, threshold)
        _annotate_rotations(events, regressor, times, feats)
        return times, feats, events, meta, {'mode': 'trained_model', 'threshold': threshold,
                                           'positive_frames': int((probs >= threshold).sum()),
                                           'rotation_model': regressor is not None,
                                           'rotation_note': rotation_unavailable,
                                           'note': 'Модель требует экспертной проверки: её честное качество — в event-метриках раздела «Обучение модели».'}
    events, signal = propose_candidates(times, feats, threshold=threshold)
    _annotate_rotations(events, None, times, feats)
    return times, feats, events, meta, {'mode': 'motion_proposals_not_trained_ai', 'threshold': threshold,
                                        'peak_signal': float(signal.max()), 'rotation_model': False, 'note': unavailable}
