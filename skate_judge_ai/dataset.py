from __future__ import annotations
import json, hashlib, re
from pathlib import Path

ROOT = Path(__file__).parent
VIDEO_DIR = ROOT / "data" / "videos"
ANN_DIR = ROOT / "data" / "annotations"
VIDEO_DIR.mkdir(parents=True, exist_ok=True); ANN_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_SUFFIXES = {'.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm'}

# An episode has exactly one training class. Execution marks (Clean, Under-rotated,
# Fall) live in `outcome` and never imply a class on their own.
JUMP_WORDS = {'jump', 'прыжок', 'j'}
NO_JUMP_WORDS = {'no jump', 'нет прыжка', 'background', 'negative', 'other'}
UNCONFIRMED_WORDS = {'', 'не оценено', 'не определено', 'не задан', 'not rated', 'unrated', 'unknown', 'none'}
ROTATION_UNKNOWN = {'', 'не указано', 'не определено', 'none', 'null', 'unknown'}
# A human marking an element marks the element, not the flight: in this dataset the
# airborne phase always sits at the beginning of a hand-drawn interval.
JUMP_CORE_SEC = 1.6

_HEX8 = re.compile(r'_[0-9a-f]{8}$')

def safe_id(name: str, content: bytes | None = None) -> str:
    # Re-uploading a file the app already saved must produce the same id, otherwise
    # the video is duplicated on disk and its annotations are orphaned.
    stem = _HEX8.sub('', Path(name).stem)
    base = ''.join(c.lower() if c.isalnum() else '_' for c in stem).strip('_')[:40] or 'video'
    digest = hashlib.sha1(content if content is not None else name.encode()).hexdigest()[:8]
    return f"{base}_{digest}"

def save_video(name: str, content: bytes):
    vid = safe_id(name, content)
    suffix = Path(name).suffix.lower() or '.mp4'
    path = VIDEO_DIR / f"{vid}{suffix}"
    if not path.exists():
        path.write_bytes(content)
    return vid, path

def annotation_path(video_id: str): return ANN_DIR / f"{video_id}.json"

def load_annotations(video_id: str):
    p=annotation_path(video_id)
    if p.exists(): return json.loads(p.read_text(encoding='utf-8'))
    return {"video_id":video_id,"events":[]}

def save_annotations(video_id: str, payload: dict):
    annotation_path(video_id).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')

def _norm(value) -> str:
    # Underscores are the storage spelling: the UI writes 'no_jump', legacy files say
    # 'No jump'. Both must reach the same class, or negatives silently never train.
    return str(value or '').strip().lower().replace('_', ' ')


def event_class(ev: dict) -> str:
    """Canonical training class of an annotated interval.

    'jump' / 'no_jump' are the only trainable classes. 'unconfirmed' covers
    intervals saved without an explicit decision; they must not teach the model.
    """
    for field in ('class', 'event_class', 'is_jump'):
        if field in ev:
            value = ev[field]
            if isinstance(value, bool):
                return 'jump' if value else 'no_jump'
            text = _norm(value)
            if text in JUMP_WORDS: return 'jump'
            if text in NO_JUMP_WORDS: return 'no_jump'
    text = _norm(ev.get('label'))
    if text in JUMP_WORDS: return 'jump'
    if text in NO_JUMP_WORDS: return 'no_jump'
    if text in UNCONFIRMED_WORDS: return 'unconfirmed'
    # Legacy files stored the execution mark in `label`; those episodes were
    # accepted as jumps by the reviewer, so keep them as positives.
    return 'jump'


def jump_core(start: float, end: float) -> tuple[float, float]:
    """Trim a hand-drawn element interval down to the plausible flight window."""
    return start, min(end, start + JUMP_CORE_SEC)


def event_rotation(ev: dict) -> float | None:
    """Revolution count confirmed by the expert, or None when it was left unset."""
    value = ev.get('rotation_count')
    if value is None or _norm(value) in ROTATION_UNKNOWN:
        return None
    try:
        count = float(value)
    except (TypeError, ValueError):
        return None
    return count if count > 0 else None


def deduped_events(events: list[dict], eps: float = 0.25) -> list[dict]:
    """Drop repeated intervals produced by re-saving the same episode."""
    out, seen = [], []
    for ev in events:
        try:
            key = (round(float(ev['start_sec']), 2), round(float(ev['end_sec']), 2))
        except (KeyError, TypeError, ValueError):
            continue
        if any(abs(key[0] - a) <= eps and abs(key[1] - b) <= eps for a, b in seen):
            continue
        seen.append(key)
        out.append(ev)
    return out


def training_intervals(events: list[dict]) -> tuple[list[tuple[float, float]], list[tuple[float, float]], int]:
    """Return (jump cores, no-jump intervals, skipped_unconfirmed) for one video."""
    jumps, negatives, skipped = [], [], 0
    for ev in deduped_events(events):
        try:
            start, end = float(ev['start_sec']), float(ev['end_sec'])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if end <= start:
            skipped += 1
            continue
        kind = event_class(ev)
        if kind == 'jump':
            jumps.append(jump_core(start, end))
        elif kind == 'no_jump':
            negatives.append((start, end))
        else:
            skipped += 1
    return jumps, negatives, skipped


def rotation_labels(events: list[dict]) -> list[tuple[float, float, float]]:
    """Flight windows whose revolution count an expert confirmed: regressor targets."""
    out = []
    for ev in deduped_events(events):
        try:
            start, end = float(ev['start_sec']), float(ev['end_sec'])
        except (KeyError, TypeError, ValueError):
            continue
        count = event_rotation(ev)
        if count is not None and end > start and event_class(ev) == 'jump':
            out.append((*jump_core(start, end), count))
    return out


def list_videos():
    out=[]
    for p in sorted(VIDEO_DIR.glob('*')):
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES:
            vid=p.stem; ann=load_annotations(vid)
            jumps, negatives, _ = training_intervals(ann.get('events', []))
            out.append({"video_id":vid,"path":str(p),"name":p.name,"events":len(ann.get('events',[])),
                        "jump_events":len(jumps),"no_jump_events":len(negatives),
                        "rotation_events":len(rotation_labels(ann.get('events', [])))})
    return sorted(out,key=lambda x:x['name'])
