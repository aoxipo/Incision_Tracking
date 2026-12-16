# -*- coding: utf-8 -*-
"""
合并同一帧中重复的切口记录。

规则：
- 按切口 id（如 “切口_001”）在同一帧内分组；
- 同一 id 出现多次时合并为 1 条：
    x, y  = 各条切口中心点的均值
    w, h  = 各条切口宽高的均值（由 bbox 计算）
  其余字段沿用该组第一条记录的属性；
- 同一帧内 id 不重复的切口保持不变。

用法：
    python merge_duplicate_incisions.py --json in.json
    python merge_duplicate_incisions.py --json in.json --output out.json
默认输出：<输入文件名>_merged.json
"""

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path


def _to_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_center(incision):
    """优先取 center 字段，缺失时用 bbox 中心。"""
    center = incision.get("center")
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        x, y = _to_float(center[0]), _to_float(center[1])
        if x is not None and y is not None:
            return x, y
    bbox = incision.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        x1, y1, x2, y2 = (_to_float(v) for v in bbox[:4])
        if None not in (x1, y1, x2, y2):
            return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return None


def get_size(incision):
    """返回 (w, h)，优先由 bbox 计算；无 bbox 时返回 None。"""
    bbox = incision.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        x1, y1, x2, y2 = (_to_float(v) for v in bbox[:4])
        if None not in (x1, y1, x2, y2):
            return abs(x2 - x1), abs(y2 - y1)
    return None


def merge_group(incisions):
    """把同一 id 的多条切口合并成一条（均值）。"""
    centers, sizes = [], []
    for inc in incisions:
        center = get_center(inc)
        if center is not None:
            centers.append(center)
        size = get_size(inc)
        if size is not None:
            sizes.append(size)

    merged = dict(incisions[0])

    if centers:
        cx = sum(c[0] for c in centers) / len(centers)
        cy = sum(c[1] for c in centers) / len(centers)
        merged["center"] = [round(cx, 3), round(cy, 3)]

    if sizes:
        w = sum(s[0] for s in sizes) / len(sizes)
        h = sum(s[1] for s in sizes) / len(sizes)
        cx = merged.get("center", [None, None])[0]
        cy = merged.get("center", [None, None])[1]
        if cx is None or cy is None:
            cx, cy = centers[0] if centers else (0.0, 0.0)
        merged["bbox"] = [
            round(cx - w / 2.0, 3),
            round(cy - h / 2.0, 3),
            round(cx + w / 2.0, 3),
            round(cy + h / 2.0, 3),
        ]
    elif not centers:
        # 既无中心也无框，保留原记录
        pass

    return merged


def merge_frame(frame):
    """合并单帧内重复 id 的切口，返回 (新切口列表, 发生合并的 id 列表)。"""
    incisions = frame.get("incisions") or []
    groups = OrderedDict()
    for inc in incisions:
        if not isinstance(inc, dict):
            continue
        key = str(inc.get("id") or "")
        groups.setdefault(key, []).append(inc)

    merged_list = []
    merged_ids = []
    for key, items in groups.items():
        if len(items) > 1:
            merged_list.append(merge_group(items))
            merged_ids.append(key)
        else:
            merged_list.append(items[0])
    return merged_list, merged_ids


def process_file(json_path, output_path=None):
    json_path = Path(json_path)
    if output_path is None:
        output_path = json_path.with_name(json_path.stem + "_merged.json")
    else:
        output_path = Path(output_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("frames", [])
    if isinstance(frames, dict):
        frame_values = list(frames.values())
    else:
        frame_values = frames

    stats = Counter()
    details = []

    for frame in frame_values:
        if not isinstance(frame, dict):
            continue
        old_items = frame.get("incisions") or []
        new_items, merged_ids = merge_frame(frame)
        if not merged_ids:
            continue
        frame["incisions"] = new_items
        stats["merged_frames"] += 1
        for key in merged_ids:
            cnt = sum(1 for it in old_items if isinstance(it, dict) and str(it.get("id") or "") == key)
            stats["merged_groups"] += 1
            stats["removed_records"] += cnt - 1
            details.append((frame.get("frame_index", frame.get("frame_id")), key, cnt))

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("=" * 50)
    print("重复切口合并完成")
    print(f"输入文件：{json_path}")
    print(f"输出文件：{output_path}")
    print(f"合并帧数：{stats['merged_frames']}")
    print(f"合并组数：{stats['merged_groups']}")
    print(f"减少记录：{stats['removed_records']}")
    print("=" * 50)
    for frame_idx, key, cnt in details[:30]:
        print(f"  Frame {frame_idx}: {key} x{cnt} -> 1")
    if len(details) > 30:
        print(f"  ... 其余 {len(details) - 30} 组省略")
    return data, output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="合并同一帧内重复的切口记录（均值）")
    parser.add_argument("--json", required=True, help="输入标注 JSON 文件")
    parser.add_argument("--output", default=None, help="输出 JSON 文件（默认 <输入名>_merged.json）")
    args = parser.parse_args()
    process_file(args.json, args.output)
