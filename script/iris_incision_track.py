"""YOLO11 pupil/iris incision tracking. Frame indices are zero-based and inclusive."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

IDS = ("切口_001", "切口_002")
METHODS = ("iris", "pupil", "iris_ellipse")


def read_annotations(data, end, width, height):
    raw = data["frames"]
    frames = {}
    for key, fr in (raw.items() if isinstance(raw, dict) else enumerate(raw)):
        fid = int(fr.get("frame_index", fr.get("frame_id", key)))
        if 0 <= fid <= end:
            frames[fid] = fr
    anchors = {}
    for fid in sorted(frames):
        fr = frames[fid]
        items = fr.get("incisions")
        if items is None:
            items = [fr.get("incision")]
        for inc in items:
            if not isinstance(inc, dict):
                continue
            ident = inc.get("id")
            if ident not in IDS or ident in anchors:
                continue
            try:
                box = np.asarray(inc.get("bbox"), dtype=float)
            except (TypeError, ValueError):
                continue
            if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                continue
            center = (box[:2] + box[2:]) / 2
            if 0 <= center[0] < width and 0 <= center[1] < height:
                anchors[ident] = dict(frame=fid, center=center.tolist(), size=(box[2:]-box[:2]).tolist())
        if len(anchors) == 2:
            break
    return frames, anchors


def fit_outer(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    # Exclude image borders and use convex hull vertices to suppress inward notches.
    h, w = mask.shape
    pts = contour[:, 0]
    pts = pts[((pts > 1) & (pts < [w-2, h-2])).all(axis=1)]
    if len(pts) < 12:
        return None
    hull = cv2.convexHull(pts)
    if len(hull) < 5:
        return None
    try:
        center, diameters, angle = cv2.fitEllipse(hull)
    except cv2.error:
        return None
    axes = np.array(diameters) / 2
    if (not np.isfinite([*center, *axes, angle]).all() or min(axes) < 3
            or max(axes) > max(w, h) or not (0 <= center[0] < w and 0 <= center[1] < h)):
        return None
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    local = (pts-center) @ rot / axes
    # Require actual contour support in at least 16 of 24 angular sectors.
    near = local[np.abs(np.linalg.norm(local, axis=1)-1) <= 0.08]
    bins = np.histogram(np.arctan2(near[:, 1], near[:, 0]), 24, (-np.pi, np.pi))[0]
    support = int(np.count_nonzero(bins))
    return dict(center=list(center), axes=axes.tolist(), angle=angle,
                S=((rot*axes) @ rot.T).tolist(), sectors=support, valid=support >= 16)


def measure(model, image, classes, size):
    result = model.predict(image, imgsz=size, retina_masks=True, verbose=False)[0]
    geo = dict(iris=None, pupil=None)
    if result.masks is None:
        return geo
    labels = result.boxes.cls.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    for i in sorted(range(len(labels)), key=scores.__getitem__, reverse=True):
        name = classes.get(int(labels[i]))
        if name not in geo or (geo[name] and geo[name]["valid"]):
            continue
        mask = result.masks.data[i].byte().cpu().numpy()
        if mask.shape != image.shape[:2]:
            raise ValueError("Mask resolution differs from original video")
        fit = fit_outer(mask)
        if fit:
            fit["confidence"] = scores[i]
            geo[name] = fit
    return geo


def predict(method, ident, anchor, initial, current, width, height):
    key = "pupil" if method == "pupil" else "iris"
    ref, now = initial[key], current[key]
    if not ref or not ref["valid"] or not now or not now["valid"]:
        return None
    offset = np.subtract(anchor["center"], ref["center"])
    if method == "iris_ellipse":
        offset = np.asarray(now["S"]) @ np.linalg.solve(ref["S"], offset)
    center = now["center"] + offset
    half = np.asarray(anchor["size"]) / 2
    inside = 0 <= center[0] < width and 0 <= center[1] < height
    return dict(id=ident, center=center.round(4).tolist(),
                bbox=np.r_[center-half, center+half].round(4).tolist(), contour=None,
                annotation_source="自动跟踪/"+method, location_source="根据历史信息推断",
                visibility_state="无法判断" if inside else "超出视野",
                model_confidence=None, model_class_id=None, annotator_confidence=None)


def save(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("video", "json", "weight", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1)
    parser.add_argument("--size", type=int, default=512, help="YOLO inference size (default: 512)")
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size must be a positive integer")
    data = json.loads(args.json.read_text(encoding="utf-8-sig"))
    cap = cv2.VideoCapture(str(args.video))
    try:
        run(args, data, cap)
    finally:
        cap.release()


def run(args, data, cap):
    width, height, count = [int(cap.get(k)) for k in
        (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)]
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = args.start_frame
    end = count-1 if args.end_frame == -1 else args.end_frame
    if not cap.isOpened() or fps <= 0 or not 0 <= start <= end < count:
        raise ValueError(f"Check video and frame range (video frames: {count})")
    frames, anchors = read_annotations(data, end, width, height)
    if not anchors:
        raise ValueError("No valid initial box for 切口_001 or 切口_002 through end-frame")
    print("Initializations:", anchors, flush=True)
    for ident in IDS:
        if ident not in anchors:
            print(f"{ident}: no initial box through frame {end}")
    out = args.output
    paths = {m: out if m == "iris" else out.with_name(out.stem+"_"+m+".json") for m in METHODS}
    cache = out.with_name(out.stem+"_geometry.jsonl")
    for path in [*paths.values(), cache]:
        if path.exists() or path.with_suffix(path.suffix+".tmp").exists():
            raise FileExistsError(f"Choose a new output name: {path}")
    from ultralytics import YOLO
    model = YOLO(str(args.weight))
    classes = {int(k): str(v).lower().strip() for k, v in model.names.items()}
    if model.task != "segment" or not {"iris", "pupil"} <= set(classes.values()):
        raise ValueError(f"Expected pupil/iris segmentation weights, got {model.task}: {classes}")
    out.parent.mkdir(parents=True, exist_ok=True)
    data.pop("frames")
    data["video_info"] = dict(data.get("video_info") or {}, video_name=args.video.name,
        video_width=width, video_height=height, fps=fps, total_frames=count)
    runs = {m: dict(data, frames=[], tracking_run=dict(method=m, initializations=anchors, imgsz=args.size,
        start_frame=start, end_frame=end, bbox_size_mode="fixed_initial", failed_initializations=[]))
        for m in METHODS}
    initial = {}
    anchor_ids = {a["frame"] for a in anchors.values()}
    previous = -1
    with cache.open("x", encoding="utf-8") as log:
        for fid in [*sorted(t for t in anchor_ids if t < start), *range(start, end+1)]:
            if fid != previous+1 and not cap.set(cv2.CAP_PROP_POS_FRAMES, fid):
                raise RuntimeError(f"Seek failed at frame {fid}")
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Decode failed at frame {fid}")
            previous = fid
            geo = measure(model, image, classes, args.size)
            log.write(json.dumps(dict(frame_index=fid, **geo), allow_nan=False)+"\n")
            if fid in anchor_ids:
                initial[fid] = geo
                for ident, a in anchors.items():
                    if a["frame"] != fid:
                        continue
                    for m, payload in runs.items():
                        ref = geo["pupil" if m == "pupil" else "iris"]
                        if not ref or not ref["valid"]:
                            print(f"{m}: failed initialization {ident} at {fid}", flush=True)
                            payload["tracking_run"]["failed_initializations"].append(ident)
            if fid < start:
                continue
            base = dict(frames.get(fid, {}))
            for field in ("incision", "incisions", "frame_id", "annotation_quality"):
                base.pop(field, None)
            for m, payload in runs.items():
                items = []
                for ident, a in anchors.items():
                    if fid >= a["frame"]:
                        inc = predict(m, ident, a, initial[a["frame"]], geo, width, height)
                        if inc:
                            items.append(inc)
                payload["frames"].append(dict(base, frame_index=fid,
                    timestamp_seconds=round(fid/fps, 6), incisions=items))
            if (fid-start+1) % 500 == 0 or fid == end:
                log.flush()
                for m, payload in runs.items():
                    payload["tracking_run"].update(saved_through_frame=fid, complete=fid == end)
                    save(paths[m], payload)
                print(f"Saved through frame {fid}/{end}", flush=True)


if __name__ == "__main__":
    main()
