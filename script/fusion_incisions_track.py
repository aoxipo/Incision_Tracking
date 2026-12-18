"""Fresh YOLO detection + iris translation, with independent incision anchors."""
import argparse
from collections import deque
import json
from pathlib import Path

import cv2
import numpy as np

from iris_incision_track import measure, read_annotations, save


def detect(model, image, size):
    result = model.predict(image, imgsz=size, conf=0.5, verbose=False)[0]
    boxes = result.boxes
    for box, score in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().tolist()):
        if score > 0.5 and np.isfinite(box).all() and np.all(box[2:] > box[:2]):
            yield box.astype(float), score


def update(fid, anchors, iris, detections, history, offsets, references, pupil, args):
    rejected = {}
    # Match every candidate against the same pre-update predictions.
    expected = {}
    groups = {}
    for name, a in anchors.items():
        if fid < a["frame"]:
            continue
        if fid == a["frame"]:
            center = np.array(a["center"])
            half = np.array(a["size"]) / 2
            history[name][fid] = (np.r_[center-half, center+half], [])
        box = history[name][next(reversed(history[name]))][0]
        center = (box[:2]+box[2:])/2
        if iris is not None and name in offsets:
            center = iris + offsets[name]
        expected[name] = center, np.linalg.norm(box[2:]-box[:2])
        groups[name] = []
    for box, score in detections:
        center = (box[:2]+box[2:])/2
        distances = sorted((np.linalg.norm(center-p), name) for name, (p, _) in expected.items())
        distance, name = distances[0]
        # Reject distant or ambiguous candidates instead of merging two tracks.
        if distance > 1.5*expected[name][1]:
            continue
        if len(distances) > 1 and distance >= 0.85*distances[1][0]:
            continue
        if fid > anchors[name]["frame"]:
            groups[name].append((box, score))
    for name, items in groups.items():
        refs = references[name]
        if fid == anchors[name]["frame"]:
            center = np.asarray(anchors[name]["center"])
        elif items:
            boxes, scores = zip(*items)
            box = np.mean(boxes, axis=0)
            center = (box[:2]+box[2:])/2
            if pupil is not None and refs:
                # Prefer the latest accepted pair at or before t-k. During
                # warmup use the first pair. Freeze the baseline on rejection.
                while len(refs) > 1 and refs[1][0] <= fid-args.motion_frames:
                    refs.popleft()
                t, old_center, old_pupil = refs[0]
                movement = float(np.linalg.norm(center-old_center))
                eye = float(np.linalg.norm(pupil-old_pupil))
                if movement > args.incision_move_px and eye < args.pupil_still_px:
                    rejected[name] = dict(reference_frame=t, incision_px=movement, pupil_px=eye)
                    while len(refs) > 1:
                        refs.pop()
                    continue
            history[name][fid] = (box, list(scores))
        else:
            continue
        if pupil is not None:
            refs.append((fid, center, pupil))
        if iris is not None:
            offsets[name] = center - iris
    return rejected


def render(rows, start, end, centers, history, width, height):
    for row in rows:
        row["incisions"] = []
        row["missing_ids"] = []
    for name, observations in history.items():
        if not observations:
            continue
        times = [t for t in observations if centers[t] is not None]
        first = max(start, next(iter(observations)))
        # Interpolate the offset, never the absolute video coordinates.
        if times:
            values = []
            for t in times:
                box = observations[t][0]
                values.append((box[:2]+box[2:])/2 - centers[t])
            grid = np.arange(first, end+1)
            shifts = np.column_stack([np.interp(grid, times, v) for v in np.array(values).T])
        previous = None
        for t in range(next(iter(observations)), end+1):
            if t in observations:
                previous = observations[t][0]
            if t < first:
                continue
            row = rows[t-start]
            scores = []
            if t in observations:
                box, scores = observations[t]
                source = "YOLO切口检测" if scores else "人工确认初始化"
            elif centers[t] is not None and times and t >= times[0]:
                point = centers[t] + shifts[t-first]
                half = (previous[2:]-previous[:2])/2
                box = np.r_[point-half, point+half]
                source = "虹膜偏移插值" if t < times[-1] else "虹膜平移"
            else:
                row["missing_ids"].append(name)
                continue
            xy = (box[:2]+box[2:])/2
            inside = 0 <= xy[0] < width and 0 <= xy[1] < height
            row["incisions"].append(dict(id=name, bbox=box.round(4).tolist(),
                center=xy.round(4).tolist(), contour=None, annotation_source=source,
                location_source="直接观察" if t in observations else "根据历史信息推断",
                visibility_state="无法判断" if inside else "超出视野",
                annotator_confidence=None, model_class_id=None,
                model_confidence=float(np.mean(scores)) if scores else None,
                detection_count=len(scores)))


def run(args, cap):
    width, height, count = [int(cap.get(k)) for k in
        (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)]
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = args.start_frame
    end = count-1 if args.end_frame == -1 else args.end_frame
    if not cap.isOpened() or fps <= 0 or not 0 <= start <= end < count:
        raise ValueError(f"Invalid video or frame range, total frames: {count}")
    data = json.loads(args.json.read_text(encoding="utf-8-sig"))
    frames, anchors = read_annotations(data, end, width, height)
    if not anchors:
        raise ValueError("No valid 切口_001 or 切口_002 box through end-frame")
    print("Initializations:", anchors, flush=True)
    from ultralytics import YOLO
    det, seg = YOLO(str(args.det_weight)), YOLO(str(args.seg_weight))
    classes = {int(k): str(v).strip().lower() for k, v in seg.names.items()}
    if det.task != "detect" or seg.task != "segment" or not {"iris", "pupil"} <= set(classes.values()):
        raise ValueError(f"Expected incision detector and iris/pupil segmenter, got {det.task}, {seg.task}, {classes}")
    data["video_info"] = dict(data.get("video_info") or {}, video_name=args.video.name,
        video_width=width, video_height=height, total_frames=count, fps=fps)
    data["frames"] = rows = []
    data["tracking_run"] = meta = dict(method="iris_detection_fusion", initializations=anchors,
        start_frame=start, end_frame=end, imgsz=args.size, confidence_gt=0.5)
    history = {name: {} for name in anchors}
    centers, offsets = {}, {}
    references = {name: deque() for name in anchors}
    meta.update(motion_frames=args.motion_frames, incision_move_px=args.incision_move_px,
                pupil_still_px=args.pupil_still_px)
    earlier = sorted({a["frame"] for a in anchors.values() if a["frame"] < start})
    last = -1
    for fid in earlier + list(range(start, end+1)):
        if fid != last+1 and not cap.set(cv2.CAP_PROP_POS_FRAMES, fid):
            raise RuntimeError(f"Seek failed at {fid}")
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Decode failed at {fid}")
        last = fid
        if fid >= start:
            rows.append(dict(frame_index=fid, timestamp_seconds=round(fid/fps, 6),
                             phase=frames.get(fid, {}).get("phase")))
        if fid >= min(a["frame"] for a in anchors.values()):
            geometry = measure(seg, image, classes, args.size)
            fit = geometry["iris"]
            pupil_fit = geometry["pupil"]
            pupil = np.array(pupil_fit["center"]) if pupil_fit and pupil_fit["valid"] else None
            centers[fid] = np.array(fit["center"]) if fit and fit["valid"] else None
            candidates = detect(det, image, args.size) if fid >= start else ()
            rejected = update(fid, anchors, centers[fid], candidates, history, offsets,
                              references, pupil, args)
            if rejected:
                rows[-1]["motion_rejections"] = rejected
        if fid >= start and ((fid-start+1) % 500 == 0 or fid == end):
            render(rows, start, fid, centers, history, width, height)
            meta.update(saved_through_frame=fid, complete=fid == end)
            save(args.output, data)
            print(f"Saved through frame {fid}/{end}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "json", "det_weight", "seg_weight", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--motion-frames", type=int, default=5, help="Motion comparison interval")
    parser.add_argument("--incision-move-px", type=float, default=10, help="Reject above this displacement if pupil is still")
    parser.add_argument("--pupil-still-px", type=float, default=3, help="Pupil displacement below this is still")
    args = parser.parse_args()
    if args.motion_frames < 1 or not all(0 < x < float("inf") for x in
                                       (args.incision_move_px, args.pupil_still_px)):
        parser.error("Motion interval and thresholds must be finite and positive")
    if args.size < 1:
        parser.error("--size must be positive")
    if args.output.exists() or args.output.with_suffix(args.output.suffix+".tmp").exists():
        parser.error("Choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    try:
        run(args, cap)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
