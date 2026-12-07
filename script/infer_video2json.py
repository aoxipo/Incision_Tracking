#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO11 视频推理 -> 白内障手术标注软件 V2.2 JSON 预标注文件

依赖：
    pip install ultralytics opencv-python

示例：
    python yolo_video_to_v22_json.py ^
        --video "D:/data/video01.mp4" ^
        --weights "runs/detect/train/weights/best.pt"

默认输出：
    视频同级目录 / 视频名_标注.json

说明：
- 每一帧都会写入 frames，未检测到目标时 incisions=[]。
- bbox 使用 V2.2 原生格式 [x1, y1, x2, y2]，原视频像素坐标。
- center 使用 [cx, cy]，原视频像素坐标。
- 分割模型存在 masks 时，同时写入 contour；检测模型 contour=null。
- 模型结果标记 annotation_source="YOLO预标注"，并保存 model_confidence。
- location_source 设为“未知”，annotator_confidence=null，避免把模型预测伪装成人工确认。
- phases/events 留空；阶段信息需要在标注软件中人工补充。
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO


PHASES = [
    "切口建立",
    "黏弹剂注入",
    "连续环形撕囊",
    "水分离",
    "超声乳化",
    "灌注抽吸",
    "晶状体囊袋抛光",
    "人工晶状体植入",
    "黏弹剂清除",
    "切口水化及抗生素处理",
]

OCCLUSION_KEYS = [
    "器械遮挡",
    "液体或液膜",
    "组织形变",
    "出血",
    "反光或眩光",
    "其他",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用 YOLO 对手术视频逐帧推理，并保存为标注软件 V2.2 JSON"
    )
    parser.add_argument("--video", required=True, help="输入视频路径")
    parser.add_argument("--weights", required=True, help="训练好的 YOLO .pt 权重路径")
    parser.add_argument("--output", default=None, help="输出 JSON 路径；默认 视频名_标注.json")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值，默认 0.25")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值，默认 0.7")
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸，默认 640")
    parser.add_argument("--device", default=None, help="设备，例如 0、0,1 或 cpu；默认由 Ultralytics 自动选择")
    parser.add_argument("--max-det", type=int, default=100, help="每帧最多检测数量")
    parser.add_argument("--class-id", type=int, default=None,
                        help="只保留指定类别 ID；单类别 incision 模型可不填")
    parser.add_argument("--half", action="store_true", help="启用 FP16（需支持半精度的 GPU）")
    parser.add_argument("--frame-step", type=int, default=1,
                        help="每隔多少帧推理一次；默认 1 表示逐帧推理。大于1时中间帧仍写入空标注")
    parser.add_argument("--overwrite", action="store_true", help="输出文件存在时允许覆盖")
    return parser.parse_args()


def to_float_list(values):
    return [float(v) for v in values]


def get_mask_contours(result, index, width, height):
    """返回第 index 个实例的轮廓点列表；无 mask 时返回 None。"""
    if result.masks is None:
        return None

    try:
        polygons = result.masks.xy
        if index >= len(polygons):
            return None
        polygon = polygons[index]
        if polygon is None or len(polygon) < 3:
            return None

        points = []
        for x, y in polygon:
            x = max(0.0, min(float(width - 1), float(x)))
            y = max(0.0, min(float(height - 1), float(y)))
            points.append([round(x, 3), round(y, 3)])

        return points if len(points) >= 3 else None
    except Exception:
        return None


def make_incision_objects(result, width, height, class_id_filter=None):
    """把 Ultralytics Results 转成 V2.2 的 incisions 数组。"""
    objects = []

    if result.boxes is None or len(result.boxes) == 0:
        return objects

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    for i, (box, confidence, cls_id) in enumerate(zip(xyxy, confs, classes)):
        if class_id_filter is not None and int(cls_id) != class_id_filter:
            continue

        x1, y1, x2, y2 = [float(v) for v in box]
        x1 = max(0.0, min(width - 1.0, x1))
        y1 = max(0.0, min(height - 1.0, y1))
        x2 = max(0.0, min(width - 1.0, x2))
        y2 = max(0.0, min(height - 1.0, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        contour = get_mask_contours(result, i, width, height)

        incision = {
            "id": f"切口_{len(objects) + 1:03d}",
            "visibility_state": "清晰可见",
            "center": [round(center_x, 3), round(center_y, 3)],
            "bbox": [
                round(x1, 3), round(y1, 3),
                round(x2, 3), round(y2, 3)
            ],
            "contour": contour,
            "direction": None,
            "location_source": "未知",
            "annotator_confidence": None,
            "annotation_source": "YOLO预标注",
            "model_confidence": round(float(confidence), 6),
            "model_class_id": int(cls_id),
        }
        objects.append(incision)

    return objects


def main():
    args = parse_args()

    video_path = Path(args.video).expanduser().resolve()
    weights_path = Path(args.weights).expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在：{video_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"模型权重不存在：{weights_path}")
    if args.frame_step < 1:
        raise ValueError("--frame-step 必须大于等于 1")
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf 必须在 0 到 1 之间")

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else video_path.with_name(video_path.stem + "_标注.json")
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"输出文件已存在：{output_path}\n如需覆盖，请添加 --overwrite，"
            "或通过 --output 指定其他路径。"
        )

    print(f"[1/4] 加载模型：{weights_path}")
    model = YOLO(str(weights_path))

    print(f"[2/4] 打开视频：{video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频：{video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0 or total_frames <= 0:
        cap.release()
        raise RuntimeError("无法读取视频的宽、高或总帧数。")

    print(
        f"视频信息：{width}×{height}, FPS={fps:.3f}, "
        f"总帧数={total_frames}, 时长={total_frames / fps if fps > 0 else 0:.2f}s"
    )
    print("[3/4] 开始逐帧推理并生成 V2.2 frames ...")

    frames = {}
    total_detections = 0
    inferred_frames = 0
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp = frame_idx / fps if fps > 0 else 0.0

            if frame_idx % args.frame_step == 0:
                predict_kwargs = {
                    "source": frame,
                    "conf": args.conf,
                    "iou": args.iou,
                    "imgsz": args.imgsz,
                    "max_det": args.max_det,
                    "verbose": False,
                    # "half": args.half,
                }
                if args.device is not None:
                    predict_kwargs["device"] = args.device

                results = model.predict(**predict_kwargs)
                result = results[0]
                incisions = make_incision_objects(
                    result, width, height, args.class_id
                )
                inferred_frames += 1
            else:
                # 跳帧时保留该帧记录，但不复制相邻帧的检测结果。
                incisions = []

            total_detections += len(incisions)

            frame_record = {
                "frame_id": frame_idx,
                "timestamp_seconds": round(timestamp, 6),
                "phase": PHASES[0],
                "incisions": incisions,
                "occlusion": {key: False for key in OCCLUSION_KEYS},
                "tissue": {
                    "roi_bbox": None,
                    "landmarks": []
                },
                "annotation_quality": {
                    "reviewed": False,
                    "annotator_id": "",
                    "notes": "YOLO 自动预标注，尚未人工复核。"
                }
            }
            frames[str(frame_idx)] = frame_record

            if (frame_idx + 1) % 100 == 0 or frame_idx + 1 == total_frames:
                print(
                    f"\r进度：{frame_idx + 1}/{total_frames} "
                    f"({(frame_idx + 1) / total_frames * 100:.1f}%) | "
                    f"累计检测实例：{total_detections}",
                    end="",
                    flush=True
                )

            frame_idx += 1
    finally:
        cap.release()

    payload = {
        "dataset_name": "白内障手术视频标注与质量评价数据集",
        # V2.2 当前程序保存时使用的 schema_version 字符串为 2.1，
        # 此处保持一致以兼容现有软件。
        "schema_version": "2.1",
        "video": {
            "video_path": str(video_path),
            "file_name": video_path.name,
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": total_frames / fps if fps > 0 else None
        },
        "coordinate_convention": (
            "原点为图像左上角，x向右，y向下；单位为原始视频像素"
        ),
        "frames": frames,
        "phases": [],
        "events": [],
        "quality_assessment": {
            "scoring_method": "arithmetic_mean_of_rated_phases",
            "total_score": None,
            "rated_phase_count": 0,
            "phase_record_count": 0,
            "note": "YOLO 自动预标注文件，尚未进行人工评分。"
        },
        "prediction_info": {
            "source": "Ultralytics YOLO",
            "weights_path": str(weights_path),
            "confidence_threshold": args.conf,
            "iou_threshold": args.iou,
            "image_size": args.imgsz,
            "frame_step": args.frame_step,
            "class_id_filter": args.class_id,
            "note": (
                "模型预测框/轮廓不是人工确认结果；"
                "请在标注软件中逐帧复核并修正。"
            )
        }
    }

    print("\n[4/4] 写入 JSON ...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    temp_path.replace(output_path)

    detected_frames = sum(
        1 for item in frames.values() if len(item["incisions"]) > 0
    )
    print("\n========== 推理完成 ==========")
    print(f"输出 JSON：{output_path}")
    print(f"写入帧数：{len(frames)}")
    print(f"执行模型推理帧数：{inferred_frames}")
    print(f"至少检测到一个切口的帧数：{detected_frames}")
    print(f"检测实例总数：{total_detections}")
    print("\n下一步：在 V2.2 标注软件中打开原视频，再加载该 JSON 进行人工复核。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        sys.exit(1)
