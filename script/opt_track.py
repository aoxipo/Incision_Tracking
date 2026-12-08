
import cv2
import json
import argparse
import numpy as np
import os
from collections import defaultdict


# ============================================================
# 1. 参数
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="基于双向光流的白内障切口位置补全"
    )

    parser.add_argument("--video", required=True, help="MP4 视频路径")
    parser.add_argument("--json", required=True, help="原始 JSON 路径")
    parser.add_argument("--output", default=None, help="输出 JSON 路径")

    parser.add_argument("--roi-radius", type=int, default=12,
                        help="局部光流 ROI 半径")

    parser.add_argument("--max-gap", type=int, default=500,
                        help="允许跟踪的最大锚点间隔（帧）")

    parser.add_argument("--min-anchor-conf", type=float, default=0.5,
                        help="YOLO 锚点最低置信度")

    parser.add_argument("--max-step", type=float, default=100.0,
                        help="单帧最大允许光流位移（像素）")

    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="低于该可信度的预测不写入 JSON")

    return parser.parse_args()


# ============================================================
# 2. JSON 读取与基础处理
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_frame_index(frame):
    try:
        return int(frame["frame_index"])
    except (KeyError, ValueError, TypeError):
        return None


def get_center(incision):
    center = incision.get("center")

    if not isinstance(center, list) or len(center) != 2:
        return None

    try:
        x, y = float(center[0]), float(center[1])
        if not np.isfinite(x) or not np.isfinite(y):
            return None
        return np.array([x, y], dtype=np.float32)
    except (ValueError, TypeError):
        return None


def is_valid_anchor(incision, min_conf):
    center = get_center(incision)

    if center is None:
        return False

    confidence = incision.get("model_confidence")

    # 没有模型置信度时，保留人工标注等已有标签
    if confidence is None:
        return True

    try:
        return float(confidence) >= min_conf
    except (ValueError, TypeError):
        return False


# ============================================================
# 3. 获取已有切口锚点
# ============================================================

def collect_anchors(data, min_conf):
    """
    按 incision ID 收集已有切口位置。
    anchors[id] = [(frame_index, incision), ...]
    """

    anchors = defaultdict(list)

    for frame in data.get("frames", []):
        frame_idx = get_frame_index(frame)

        if frame_idx is None:
            continue

        for incision in frame.get("incisions", []):
            if not is_valid_anchor(incision, min_conf):
                continue

            incision_id = incision.get("id")

            if not incision_id:
                continue

            anchors[incision_id].append(
                (frame_idx, incision)
            )

    for incision_id in anchors:
        anchors[incision_id].sort(key=lambda x: x[0])

    top_2_keys = sorted( anchors, key=lambda k: len(anchors[k]), reverse=True)[:2]
    anchors = {k: anchors[k] for k in top_2_keys}

    return anchors


# ============================================================
# 4. 读取两个锚点之间的视频帧
# ============================================================

def load_gray_segment(cap, start, end):
    """
    读取 [start, end] 范围内的灰度帧。
    返回列表，索引 0 对应 start。
    """

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    frames = []

    for _ in range(end - start + 1):
        ret, frame = cap.read()

        if not ret:
            return None

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        frames.append(gray)

    return frames


# ============================================================
# 5. 计算局部光流
# ============================================================

def calculate_local_flow(flow, point, radius):
    """
    在切口中心附近提取光流中值。
    返回：
        displacement: [dx, dy]
        quality: 局部光流一致性评分
    """

    x, y = point

    x = int(round(x))
    y = int(round(y))

    h, w = flow.shape[:2]

    x1 = max(0, x - radius)
    x2 = min(w, x + radius + 1)

    y1 = max(0, y - radius)
    y2 = min(h, y + radius + 1)

    roi = flow[y1:y2, x1:x2]

    if roi.size == 0:
        return None, 0.0

    vectors = roi.reshape(-1, 2)

    valid = np.isfinite(vectors).all(axis=1)
    vectors = vectors[valid]

    if len(vectors) < 10:
        return None, 0.0

    # 使用中值，降低异常光流影响
    median_flow = np.median(vectors, axis=0)

    deviations = np.linalg.norm(
        vectors - median_flow, axis=1
    )

    mad = float(np.median(deviations))

    # 局部光流一致性
    quality = np.exp(-mad / 4.0)

    return median_flow.astype(np.float32), float(quality)

def calculate_lk_flow_a( prev_gray, curr_gray, point, radius=25):

    x, y = point

    h, w = prev_gray.shape

    mask = np.zeros((h, w), dtype=np.uint8)

    x1 = max(0, int(x - radius))
    x2 = min(w, int(x + radius))
    y1 = max(0, int(y - radius))
    y2 = min(h, int(y + radius))

    mask[y1:y2, x1:x2] = 255

    p0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=100,
        qualityLevel=0.01,
        minDistance=5,
        mask=mask,
        blockSize=7
    )

    if p0 is None or len(p0) < 5:
        return None, 0.0

    p1, status, error = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        p0,
        None,
        winSize=(21, 21),
        maxLevel=2,
        criteria=(
            cv2.TERM_CRITERIA_EPS |
            cv2.TERM_CRITERIA_COUNT,
            20,
            0.03
        )
    )

    if p1 is None:
        return None, 0.0

    valid = status.reshape(-1) == 1

    old_points = p0.reshape(-1, 2)[valid]
    new_points = p1.reshape(-1, 2)[valid]

    if len(old_points) < 5:
        return None, 0.0

    displacement = new_points - old_points

    median_flow = np.median(
        displacement,
        axis=0
    )

    deviations = np.linalg.norm(
        displacement - median_flow,
        axis=1
    )

    quality = min(
        1.0,
        len(old_points) / 20.0
    ) * np.exp(-np.median(deviations) / 4.0)

    return median_flow.astype(np.float32), float(quality)

def calculate_lk_flow( prev_gray, curr_gray, point, radius=25):

    point = point.astype(np.float32)
    """
    x, y = point
    h, w = prev_gray.shape

    mask = np.zeros((h, w), dtype=np.uint8)

    x1 = max(0, int(x - radius))
    x2 = min(w, int(x + radius))
    y1 = max(0, int(y - radius))
    y2 = min(h, int(y + radius))

    mask[y1:y2, x1:x2] = 255

    p0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=100,
        qualityLevel=0.01,
        minDistance=5,
        mask=mask,
        blockSize=7
    )

    if p0 is None or len(p0) < 5:
        return None, 0.0
    """

    p0 = np.array([[point]])
    p1, status, error = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        p0,
        None,
        winSize=(21, 21),
        maxLevel=2,
        criteria=(
            cv2.TERM_CRITERIA_EPS |
            cv2.TERM_CRITERIA_COUNT,
            20,
            0.03
        )
    )

    if p1 is None:
        return None, 0.0

    valid = status.reshape(-1) == 1

    old_points = p0.reshape(-1, 2)[valid]
    new_points = p1.reshape(-1, 2)[valid]

    displacement = new_points - old_points

    median_flow = np.median(
        displacement,
        axis=0
    )

    deviations = np.linalg.norm(
        displacement - median_flow,
        axis=1
    )

    quality = min(
        1.0,
        len(old_points) / 1
    ) * np.exp(-np.median(deviations) / 4.0)

    return median_flow.astype(np.float32), float(quality)

# ============================================================
# 6. Farneback 光流
# ============================================================

def calculate_flow(img1, img2):
    return cv2.calcOpticalFlowFarneback(
        img1,
        img2,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )


# ============================================================
# 7. 单方向跟踪
# ============================================================

def track_direction(
    gray_frames,
    start_point,
    direction,
    roi_radius,
    max_step
):
    """
    direction:
        1  正向跟踪
       -1  反向跟踪

    返回：
        positions: 每帧预测位置
        qualities: 每帧局部光流质量
    """

    n = len(gray_frames)

    positions = [None] * n
    qualities = [0.0] * n

    if direction == 1:
        start_index = 0
        end_index = n - 1
    else:
        start_index = n - 1
        end_index = 0

    positions[start_index] = np.array(
        start_point, dtype=np.float32
    )

    qualities[start_index] = 1.0

    current = positions[start_index].copy()

    step = direction

    i = start_index

    while i != end_index:

        j = i + step

        """
        # 根据方向计算相邻帧光流 稠密光流
        if direction == 1:
            flow = calculate_flow(
                gray_frames[i],
                gray_frames[j]
            )
        else:
            flow = calculate_flow(
                gray_frames[i],
                gray_frames[j]
            )

        displacement, quality = calculate_local_flow(
            flow,
            current,
            roi_radius
        )
        """
        
        # LK光流
        displacement, quality = calculate_lk_flow(
            gray_frames[i],
            gray_frames[j],
            current,
            radius=roi_radius
        )

        if displacement is None:
            break

        # 防止异常大位移
        magnitude = float(np.linalg.norm(displacement))

        if magnitude > max_step:
            break

        current = current + displacement

        positions[j] = current.copy()
        qualities[j] = quality

        i = j

    return positions, qualities


# ============================================================
# 8. 双向跟踪与融合
# ============================================================

def bidirectional_tracking(
    gray_frames,
    left_point,
    right_point,
    roi_radius,
    max_step
):
    """
    左侧锚点正向跟踪
    右侧锚点反向跟踪
    两条轨迹加权融合
    """

    n = len(gray_frames)

    forward_pos, forward_q = track_direction(
        gray_frames,
        left_point,
        1,
        roi_radius,
        max_step
    )

    backward_pos = forward_pos
    backward_q = forward_q

    """
    backward_pos, backward_q = track_direction(
        gray_frames,
        right_point,
        -1,
        roi_radius,
        max_step
    )
    """
    results = []

    for i in range(n):

        # 两端原始锚点不修改
        if i == 0 or i == n - 1:
            results.append(None)
            continue

        pf = forward_pos[i]
        pb = backward_pos[i]

        if pf is None or pb is None:
            results.append(None)
            continue

        # 双向预测差异
        disagreement = float(
            np.linalg.norm(pf - pb)
        )

        # 根据距离进行加权
        alpha = i / (n - 1)

        point = (
            (1.0 - alpha) * pf +
            alpha * pb
        )

        # 双向一致性评分
        consistency = np.exp(
            -disagreement / 8.0
        )

        flow_quality = np.sqrt(
            max(0.0, forward_q[i]) *
            max(0.0, backward_q[i])
        )

        confidence = float(
            consistency * flow_quality
        )

        results.append({
            "center": point.tolist(),
            "confidence": confidence,
            "disagreement": disagreement
        })

    return results


# ============================================================
# 9. 生成预测切口标注
# ============================================================

def create_prediction(
    incision_id,
    result,
    left_inc,
    right_inc,
    alpha
):
    center = result["center"]

    def get_bbox_size(inc):
        bbox = inc.get("bbox")

        if not isinstance(bbox, list) or len(bbox) != 4:
            return None

        try:
            width = float(bbox[2]) - float(bbox[0])
            height = float(bbox[3]) - float(bbox[1])

            if width <= 0 or height <= 0:
                return None

            return width, height

        except (ValueError, TypeError):
            return None

    size1 = get_bbox_size(left_inc)
    size2 = get_bbox_size(right_inc)

    if size1 is not None and size2 is not None:
        width = (1 - alpha) * size1[0] + alpha * size2[0]
        height = (1 - alpha) * size1[1] + alpha * size2[1]
    elif size1 is not None:
        width, height = size1
    elif size2 is not None:
        width, height = size2
    else:
        width, height = 30.0, 30.0

    x, y = center

    return {
        "id": incision_id,
        "center": [round(x, 3), round(y, 3)],
        "bbox": [
            round(x - width / 2, 3),
            round(y - height / 2, 3),
            round(x + width / 2, 3),
            round(y + height / 2, 3)
        ],
        "contour": None,
        "visibility_state": "待人工复核",
        "location_source": "光流预测",
        "annotator_confidence": None,
        "annotation_source": "自动跟踪",
        "model_confidence": None,
        "tracking_confidence": round(
            result["confidence"], 4
        ),
        "tracking_method": "bidirectional_farneback",
        "tracking_disagreement": round(
            result["disagreement"], 3
        ),
        "direction": None
    }


# ============================================================
# 10. 主处理流程
# ============================================================

def main():

    args = parse_args()

    output_path = args.output

    if output_path is None:
        base, ext = os.path.splitext(args.json)
        output_path = base + "_tracked.json"

    print("[1/5] 读取 JSON...")

    data = load_json(args.json)

    print("[2/5] 提取切口锚点...")

    anchors = collect_anchors(
        data,
        args.min_anchor_conf
    )

    for incision_id, items in anchors.items():
        print(
            f"  {incision_id}: {len(items)} 个有效锚点"
        )

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        raise RuntimeError("无法打开视频")

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        raise RuntimeError("视频 FPS 无效")

    # 建立帧索引映射
    frame_map = {}

    for frame in data.get("frames", []):
        idx = get_frame_index(frame)

        if idx is not None:
            frame_map[idx] = frame

    print("[3/5] 开始双向光流跟踪...")

    added_count = 0

    for incision_id, items in anchors.items():

        if len(items) < 2:
            continue

        print(f"\n处理切口：{incision_id}")

        for k in range(len(items) - 1):

            left_idx, left_inc = items[k]
            right_idx, right_inc = items[k + 1]

            gap = right_idx - left_idx

            if gap <= 1:
                continue

            if gap > args.max_gap:
                print(
                    f"  跳过 {left_idx}-{right_idx}: "
                    f"间隔 {gap} 帧超过限制"
                )
                continue

            if left_idx < 0 or right_idx >= total_frames:
                continue

            print(
                f"  跟踪区间：{left_idx} -> {right_idx}"
            )

            left_point = get_center(left_inc)
            right_point = get_center(right_inc)

            gray_frames = load_gray_segment(
                cap,
                left_idx,
                right_idx
            )

            if gray_frames is None:
                print("  视频读取失败，跳过")
                continue

            results = bidirectional_tracking(
                gray_frames,
                left_point,
                right_point,
                args.roi_radius,
                args.max_step
            )

            for local_idx in range(1, gap):

                frame_idx = left_idx + local_idx

                result = results[local_idx]

                if result is None:
                    continue

                if result["confidence"] < args.min_confidence:
                    continue

                if frame_idx not in frame_map:

                    frame_map[frame_idx] = {
                        "frame_index": str(frame_idx),
                        "timestamp_seconds": round(
                            frame_idx / fps, 4
                        ),
                        "incisions": []
                    }

                frame = frame_map[frame_idx]

                existing = frame.setdefault(
                    "incisions", []
                )

                # 不覆盖已有标注
                if any(
                    inc.get("id") == incision_id
                    for inc in existing
                ):
                    continue

                alpha = local_idx / gap

                prediction = create_prediction(
                    incision_id,
                    result,
                    left_inc,
                    right_inc,
                    alpha
                )

                existing.append(prediction)

                added_count += 1

    cap.release()

    print("[4/5] 整理 JSON...")

    data["frames"] = sorted(
        frame_map.values(),
        key=lambda f: get_frame_index(f)
        if get_frame_index(f) is not None else -1
    )

    data["tracking_info"] = {
        "method": "bidirectional_farneback",
        "roi_radius": args.roi_radius,
        "max_gap": args.max_gap,
        "min_anchor_confidence": args.min_anchor_conf,
        "max_step": args.max_step,
        "generated_count": added_count,
        "source": "03_optical_flow_tracking.py"
    }

    print("[5/5] 保存结果...")

    save_json(data, output_path)

    print("\n处理完成")
    print(f"新增切口预测：{added_count}")
    print(f"输出文件：{output_path}")


if __name__ == "__main__":
    main()
