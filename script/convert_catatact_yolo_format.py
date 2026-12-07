#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将白内障手术切口标注软件 V2.2 的 JSON 转换为 Ultralytics YOLO11 数据集。

支持：
  --task detect   使用 bbox（若没有 bbox，可由有效 contour 计算外接框）
  --task segment  使用 contour 多边形（不会把矩形框伪造为分割轮廓）

默认 JSON：视频同目录、同文件名主体 + "_标注.json"
默认输出：视频同目录、同文件名主体 + "_yolo11_dataset"
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2


VISIBLE_STATES = {"清晰可见", "部分可见"}
IMAGE_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpeg", ".mpg"}


def infer_json_path(video_path: Path) -> Path:
    return video_path.with_name(video_path.stem + "_标注.json")


def clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


def valid_bbox(bbox, width, height):
    """V2.2 bbox 格式为 [x1, y1, x2, y2]，坐标是原视频像素。"""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(x) for x in bbox]
    except (TypeError, ValueError):
        return None

    x1 = clamp(x1, 0, width - 1)
    y1 = clamp(y1, 0, height - 1)
    x2 = clamp(x2, 0, width - 1)
    y2 = clamp(y2, 0, height - 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def valid_polygon(contour, width, height):
    if not isinstance(contour, list) or len(contour) < 3:
        return None
    points = []
    try:
        for p in contour:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                return None
            points.append((clamp(p[0], 0, width - 1),
                           clamp(p[1], 0, height - 1)))
    except (TypeError, ValueError):
        return None

    # 去除连续重复点
    cleaned = []
    for p in points:
        if not cleaned or p != cleaned[-1]:
            cleaned.append(p)
    if len(cleaned) < 3:
        return None
    area = abs(cv2.contourArea(
        __import__("numpy").array(cleaned, dtype="float32").reshape(-1, 1, 2)
    ))
    if area < 4:
        return None
    return cleaned


def bbox_from_polygon(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def yolo_box_line(box, width, height, class_id=0):
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def yolo_segment_line(poly, width, height, class_id=0):
    values = []
    for x, y in poly:
        values.extend((x / width, y / height))
    return str(class_id) + " " + " ".join(f"{v:.6f}" for v in values)


def extract_frame(cap, frame_index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    return frame if ok else None


def collect_instances(frame_annotation, width, height, task, include_inferred):
    """
    只使用明确可见的切口；默认排除完全不可见、超出视野、无法判断。
    默认也排除 location_source 为推断的标注，避免把推断位置当成直接观察真值。
    """
    incisions = frame_annotation.get("incisions")
    if not isinstance(incisions, list):
        # 兼容旧版单切口字段
        old = frame_annotation.get("incision")
        incisions = [old] if isinstance(old, dict) else []

    lines = []
    for inc in incisions:
        if not isinstance(inc, dict):
            continue
        if inc.get("visibility_state", "清晰可见") not in VISIBLE_STATES:
            continue
        if not include_inferred and inc.get("location_source", "直接观察") != "直接观察":
            continue

        poly = valid_polygon(inc.get("contour"), width, height)
        box = valid_bbox(inc.get("bbox"), width, height)

        if task == "segment":
            # 分割任务只接受真实手工轮廓，不从 bbox 生成矩形伪轮廓。
            if poly is None:
                continue
            lines.append(yolo_segment_line(poly, width, height))
        else:
            # 检测任务优先使用 bbox；没有 bbox 时可由人工轮廓求外接框。
            if box is None and poly is not None:
                box = valid_bbox(bbox_from_polygon(poly), width, height)
            if box is None:
                # 仅有中心点无法构造可信检测框，跳过。
                continue
            lines.append(yolo_box_line(box, width, height))

    return lines


def parse_video_entry(video_path: Path, json_arg=None):
    if not video_path.is_file():
        raise FileNotFoundError(f"找不到视频：{video_path}")
    json_path = Path(json_arg).expanduser().resolve() if json_arg else infer_json_path(video_path)
    if not json_path.is_file():
        raise FileNotFoundError(
            f"找不到标注 JSON：{json_path}\n"
            "请确认 JSON 与视频同目录，且文件名为“视频名_标注.json”，"
            "或通过 --json 显式指定。"
        )
    with json_path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), dict):
        raise ValueError(f"JSON 格式不符合标注软件 V2.2 的结构（缺少 frames）：{json_path}")
    return video_path, json_path, payload


def main():
    parser = argparse.ArgumentParser(
        description="将白内障切口标注 JSON 转换为 YOLO11 数据集"
    )
    parser.add_argument("video", nargs="?", help="输入视频路径")
    parser.add_argument("--json", help="标注 JSON 路径；默认自动寻找同目录的 视频名_标注.json")
    parser.add_argument("--task", choices=("detect", "segment"), default="detect",
                        help="detect=YOLO检测框；segment=YOLO实例分割轮廓（默认 detect）")
    parser.add_argument("--output", help="数据集输出目录")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="验证集比例，默认 0.2")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--include-inferred", action="store_true",
                        help="将位置来源为推断的切口也作为训练标签；默认排除")
    parser.add_argument("--overwrite", action="store_true",
                        help="输出目录已存在时先删除再生成")
    args = parser.parse_args()

    video_text = args.video
    if not video_text:
        video_text = input("请输入视频文件完整路径：").strip().strip('"').strip("'")
    video_path = Path(video_text).expanduser().resolve()

    try:
        video_path, json_path, payload = parse_video_entry(video_path, args.json)
    except Exception as e:
        print(f"[错误] {e}")
        sys.exit(1)

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        print(f"[错误] OpenCV 无法打开视频：{video_path}")
        sys.exit(1)

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0.0)

    meta = payload.get("video", {})
    # 以当前视频实际读取到的尺寸为准；标注坐标来自原始视频像素。
    if meta.get("width") and meta.get("height"):
        if int(meta["width"]) != width or int(meta["height"]) != height:
            print("[警告] JSON 中记录的视频尺寸与当前视频尺寸不一致，"
                  "将按当前视频尺寸归一化，请确认视频未被重新编码/裁剪。")

    output_dir = (Path(args.output).expanduser().resolve() if args.output
                  else video_path.parent / f"{video_path.stem}_yolo11_dataset")
    if output_dir.exists():
        if not args.overwrite:
            print(f"[错误] 输出目录已存在：{output_dir}\n"
                  "请换一个 --output 路径，或添加 --overwrite。")
            video.release()
            sys.exit(1)
        shutil.rmtree(output_dir)

    images_train = output_dir / "images" / "train"
    images_val = output_dir / "images" / "val"
    labels_train = output_dir / "labels" / "train"
    labels_val = output_dir / "labels" / "val"
    for d in (images_train, images_val, labels_train, labels_val):
        d.mkdir(parents=True, exist_ok=True)

    frame_items = []
    for frame_key, ann in payload["frames"].items():
        if not isinstance(ann, dict):
            continue
        try:
            frame_idx = int(ann.get("frame_id", frame_key))
        except (TypeError, ValueError):
            continue
        if frame_idx < 0 or frame_idx >= total_frames:
            continue
        labels = collect_instances(
            ann, width, height, args.task, args.include_inferred
        )
        # 没有有效可见目标的帧默认不导出为空标签，避免把“未标注/未画框”
        # 错当成明确的负样本。
        if labels:
            frame_items.append((frame_idx, labels))

    if not frame_items:
        video.release()
        print("[错误] 没有找到可用于训练的有效标签帧。")
        print("检测任务需要 bbox 或 contour；分割任务需要至少 3 个有效轮廓点。")
        print("同时默认只导出“清晰可见/部分可见”且“直接观察”的切口。")
        sys.exit(2)

    # 对单视频按帧随机划分。相邻帧可能进入不同集合，正式评估时需注意视频帧相关性。
    rng = random.Random(args.seed)
    rng.shuffle(frame_items)
    val_count = int(round(len(frame_items) * args.val_ratio))
    if len(frame_items) >= 2 and args.val_ratio > 0:
        val_count = max(1, min(len(frame_items) - 1, val_count))
    else:
        val_count = 0
    val_indices = {idx for idx, _ in frame_items[:val_count]}

    exported = {"train": 0, "val": 0}
    exported_instances = {"train": 0, "val": 0}
    skipped_read = 0
    used_names = set()

    # 排序后按原视频帧号导出，便于复核。
    for frame_idx, labels in sorted(frame_items, key=lambda x: x[0]):
        frame = extract_frame(video, frame_idx)
        if frame is None:
            skipped_read += 1
            continue
        split = "val" if frame_idx in val_indices else "train"
        image_dir = images_val if split == "val" else images_train
        label_dir = labels_val if split == "val" else labels_train

        # 文件名带视频主体和帧号，避免同目录下文件名冲突。
        stem = f"{video_path.stem}_frame_{frame_idx:08d}"
        if stem in used_names:
            stem += f"_{len(used_names)}"
        used_names.add(stem)

        image_path = image_dir / f"{stem}.jpg"
        label_path = label_dir / f"{stem}.txt"
        if not cv2.imwrite(str(image_path), frame):
            print(f"[警告] 图像写入失败，跳过帧 {frame_idx}")
            continue
        label_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
        exported[split] += 1
        exported_instances[split] += len(labels)

    video.release()

    yaml_text = (
        f"path: {output_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: incision\n"
    )
    if args.task == "segment":
        yaml_text = (
            f"path: {output_dir.as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: incision\n"
        )
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    print("\n========== 转换完成 ==========")
    print(f"任务类型：YOLO11 {args.task}")
    print(f"视频：{video_path}")
    print(f"标注：{json_path}")
    print(f"视频尺寸：{width} × {height}，FPS={fps:.3f}，总帧数={total_frames}")
    print(f"训练集：{exported['train']} 帧，{exported_instances['train']} 个切口实例")
    print(f"验证集：{exported['val']} 帧，{exported_instances['val']} 个切口实例")
    print(f"读取失败帧：{skipped_read}")
    print(f"数据集配置：{yaml_path}")
    print("\n训练示例：")
    if args.task == "detect":
        print(f'from ultralytics import YOLO')
        print(f'model = YOLO("yolo11s.pt")')
        print(f'model.train(data=r"{yaml_path}", imgsz=640, epochs=150, batch=16)')
    else:
        print('from ultralytics import YOLO')
        print('model = YOLO("yolo11s-seg.pt")')
        print(f'model.train(data=r"{yaml_path}", imgsz=640, epochs=150, batch=8)')


if __name__ == "__main__":
    main()
