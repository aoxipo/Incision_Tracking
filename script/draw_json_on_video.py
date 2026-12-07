# -*- coding: utf-8 -*-
"""
将白内障切口标注 JSON 绘制到原始视频中。

示例（PowerShell）：
python draw_cataract_json_on_video.py `
  --video "D:\白内障数据\手术视频.mp4" `
  --json "D:\白内障数据\手术视频_标注.json" `
  --output "D:\白内障数据\演示结果" `
  --show-confidence `
  --show-box `
  --show-center

默认处理完整视频（第 0 帧到最后一帧）。
帧编号采用从 0 开始的编号。
输出文件名：原视频文件名_track.mp4
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="将切口标注 JSON 绘制到视频中，支持 Windows 中文路径。"
    )
    parser.add_argument("--video", required=True, help="输入视频路径")
    parser.add_argument("--json", required=True, dest="json_path",
                        help="标注 JSON 文件路径")
    parser.add_argument("--output", required=True,
                        help="输出目录；输出文件名自动生成为 原视频名_track.mp4")

    parser.add_argument("--start-frame", type=int, default=0,
                        help="起始帧，0-based，默认 0")
    parser.add_argument("--end-frame", type=int, default=-1,
                        help="结束帧，0-based，包含该帧；默认 -1，表示视频最后一帧")

    parser.add_argument("--show-confidence", action="store_true",
                        help="显示模型置信度，默认不显示")
    parser.add_argument("--show-box", action=argparse.BooleanOptionalAction,
                        default=True, help="显示边界框，默认显示；可用 --no-show-box 关闭")
    parser.add_argument("--show-center", action=argparse.BooleanOptionalAction,
                        default=True, help="显示中心点，默认显示；可用 --no-show-center 关闭")
    parser.add_argument("--show-contour", action=argparse.BooleanOptionalAction,
                        default=True, help="存在真实轮廓时绘制轮廓，默认显示")
    parser.add_argument("--show-id", action=argparse.BooleanOptionalAction,
                        default=True, help="显示切口 ID，默认显示")
    parser.add_argument("--fourcc", default="mp4v",
                        help="输出编码，默认 mp4v；可尝试 avc1")
    parser.add_argument("--overwrite", action="store_true",
                        help="目标文件已存在时允许覆盖")
    return parser.parse_args()


def make_ascii_temp_dir():
    """
    创建尽可能不含中文的临时目录。
    Windows 优先使用 C:\\Windows\\Temp，避免用户名或工作目录含中文。
    """
    candidates = []
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidates.append(Path(system_root) / "Temp")
    candidates.append(Path(tempfile.gettempdir()))

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            # OpenCV/FFmpeg 在 Windows 下使用的临时路径尽量只含 ASCII 字符。
            str(candidate).encode("ascii")
            return candidate
        except (OSError, UnicodeEncodeError):
            continue

    raise RuntimeError(
        "无法找到纯英文临时目录。请检查 C:\\Windows\\Temp 是否存在且可写。"
    )


def open_video_unicode(video_path: Path, temp_dir: Path):
    """
    优先直接用 FFmpeg 后端打开原始路径。
    若 OpenCV/FFmpeg 无法处理中文路径，则复制到 ASCII 临时路径后重试。
    返回：(VideoCapture, 临时副本路径或 None)
    """
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if cap.isOpened():
        return cap, None

    cap.release()

    suffix = video_path.suffix if video_path.suffix else ".mp4"
    ascii_copy = temp_dir / f"input_{uuid.uuid4().hex}{suffix}"
    try:
        shutil.copy2(str(video_path), str(ascii_copy))
    except Exception as exc:
        raise RuntimeError(
            f"无法读取输入视频，也无法复制到临时英文路径。\n"
            f"输入视频：{video_path}\n原因：{exc}"
        ) from exc

    cap = cv2.VideoCapture(str(ascii_copy), cv2.CAP_FFMPEG)
    if cap.isOpened():
        print("[信息] 原始路径读取失败，已通过英文临时路径打开视频。")
        return cap, ascii_copy

    cap.release()
    try:
        ascii_copy.unlink(missing_ok=True)
    except Exception:
        pass

    raise RuntimeError(
        "无法打开输入视频。请确认视频文件完整，并检查当前 OpenCV 是否支持 FFmpeg。"
    )


def load_json(json_path: Path):
    # pathlib.open 使用 Python 文件接口，支持 Windows 中文路径。
    try:
        with json_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"JSON 格式错误：第 {exc.lineno} 行，第 {exc.colno} 列：{exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError("JSON 根节点应为对象（dict）。")
    return data


def to_float_pair(value):
    if value is None:
        return None

    if isinstance(value, dict):
        x = value.get("x", value.get("cx"))
        y = value.get("y", value.get("cy"))
        if x is None or y is None:
            return None
        try:
            return float(x), float(y)
        except (TypeError, ValueError):
            return None

    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    return None


def parse_bbox(obj):
    """支持 [x1,y1,x2,y2] 以及常见字典形式。"""
    bbox = obj.get("bbox", obj.get("box"))
    if bbox is None:
        return None

    try:
        if isinstance(bbox, dict):
            if all(k in bbox for k in ("x1", "y1", "x2", "y2")):
                x1, y1, x2, y2 = (
                    bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
                )
            elif all(k in bbox for k in ("x", "y", "width", "height")):
                x1, y1 = bbox["x"], bbox["y"]
                x2, y2 = float(x1) + float(bbox["width"]), float(y1) + float(bbox["height"])
            else:
                return None
        elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            x1, y1, x2, y2 = bbox[:4]
        else:
            return None

        x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return x1, y1, x2, y2
    except (TypeError, ValueError):
        return None


def parse_contour(obj):
    """
    支持 contour=[[x,y], ...]、多边形点集，
    以及 Ultralytics 风格的单个点集。
    """
    contour = obj.get("contour", obj.get("polygon", obj.get("points")))
    if contour is None:
        return None

    # 兼容多边形外面又包了一层的情况。
    if isinstance(contour, dict):
        contour = contour.get("points", contour.get("coordinates"))

    try:
        arr = np.asarray(contour, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 3:
            return None
        return np.round(arr[:, :2]).astype(np.int32).reshape((-1, 1, 2))
    except (TypeError, ValueError):
        return None


def get_instances(frame_obj):
    if not isinstance(frame_obj, dict):
        return []

    instances = frame_obj.get("incisions")
    if instances is None:
        instances = frame_obj.get("annotations")
    if instances is None:
        instances = frame_obj.get("objects")
    if instances is None:
        one = frame_obj.get("incision")
        if isinstance(one, dict):
            instances = [one]

    if isinstance(instances, dict):
        instances = [instances]
    return instances if isinstance(instances, list) else []


def get_frame_map(data):
    """
    返回 frame_index -> frame 标注对象。
    兼容 frames 为 list 或 dict 的 JSON 结构。
    """
    frames = data.get("frames", [])
    result = {}

    if isinstance(frames, list):
        for list_index, frame_obj in enumerate(frames):
            if not isinstance(frame_obj, dict):
                continue
            raw_index = frame_obj.get(
                "frame_index",
                frame_obj.get("frame_id", frame_obj.get("frame_number", list_index))
            )
            try:
                frame_index = int(raw_index)
            except (TypeError, ValueError):
                frame_index = list_index
            result[frame_index] = frame_obj

    elif isinstance(frames, dict):
        for key, frame_obj in frames.items():
            if not isinstance(frame_obj, dict):
                continue
            raw_index = frame_obj.get("frame_index", frame_obj.get("frame_id", key))
            try:
                frame_index = int(raw_index)
            except (TypeError, ValueError):
                try:
                    frame_index = int(key)
                except (TypeError, ValueError):
                    continue
            result[frame_index] = frame_obj

    return result


def choose_chinese_font(size=22):
    """尝试加载 Windows 中文字体；找不到时回退到 PIL 默认字体。"""
    candidates = []
    if os.name == "nt":
        windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        candidates.extend([
            windir / "Fonts" / "msyh.ttc",
            windir / "Fonts" / "simhei.ttf",
            windir / "Fonts" / "simsun.ttc",
        ])

    for font_path in candidates:
        if font_path.exists():
            try:
                from PIL import ImageFont
                return ImageFont.truetype(str(font_path), size=size)
            except Exception:
                pass

    try:
        from PIL import ImageFont
        return ImageFont.load_default()
    except Exception:
        return None


def draw_text(frame, text, origin, font, color=(0, 255, 255)):
    """使用 PIL 绘制文字，兼容中文 ID。"""
    if not text:
        return frame

    try:
        from PIL import Image, ImageDraw
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        x, y = int(origin[0]), int(origin[1])

        if font is not None:
            # 文字背景，提升复杂手术画面中的可读性。
            try:
                left, top, right, bottom = draw.textbbox((x, y), text, font=font)
                draw.rectangle((left - 2, top - 1, right + 2, bottom + 2),
                               fill=(0, 0, 0))
            except Exception:
                pass
            draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
        else:
            # PIL 默认字体不一定支持中文，至少保证英文置信度可显示。
            draw.text((x, y), text.encode("ascii", "replace").decode("ascii"),
                      fill=(color[2], color[1], color[0]))

        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except Exception:
        return frame


def draw_instances(frame, instances, args, font):
    height, width = frame.shape[:2]

    for index, obj in enumerate(instances):
        if not isinstance(obj, dict):
            continue

        color = (0, 220, 0) if index % 2 == 0 else (0, 165, 255)
        incision_id = str(
            obj.get("id", obj.get("incision_id", f"incision_{index + 1:03d}"))
        )

        contour = parse_contour(obj)
        if args.show_contour and contour is not None:
            contour[:, 0, 0] = np.clip(contour[:, 0, 0], 0, width - 1)
            contour[:, 0, 1] = np.clip(contour[:, 0, 1], 0, height - 1)
            cv2.polylines(frame, [contour], True, color, 2, cv2.LINE_AA)

        bbox = parse_bbox(obj)
        if args.show_box and bbox is not None:
            x1, y1, x2, y2 = bbox
            p1 = (int(np.clip(round(x1), 0, width - 1)),
                  int(np.clip(round(y1), 0, height - 1)))
            p2 = (int(np.clip(round(x2), 0, width - 1)),
                  int(np.clip(round(y2), 0, height - 1)))
            cv2.rectangle(frame, p1, p2, color, 2, cv2.LINE_AA)

        center = to_float_pair(obj.get("center", obj.get("centroid")))
        if center is None and bbox is not None:
            x1, y1, x2, y2 = bbox
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

        if args.show_center and center is not None:
            cx = int(np.clip(round(center[0]), 0, width - 1))
            cy = int(np.clip(round(center[1]), 0, height - 1))
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 8, (255, 255, 255), 1, cv2.LINE_AA)

        labels = []
        if args.show_id:
            labels.append(incision_id)

        if args.show_confidence:
            confidence = obj.get(
                "model_confidence",
                obj.get("confidence", obj.get("score", None))
            )
            if confidence is not None:
                try:
                    labels.append(f"Conf: {float(confidence):.3f}")
                except (TypeError, ValueError):
                    labels.append(f"Conf: {confidence}")

        if labels:
            if bbox is not None:
                text_x, text_y = int(bbox[0]), max(0, int(bbox[1]) - 28)
            elif center is not None:
                text_x, text_y = int(center[0]), max(0, int(center[1]) - 28)
            else:
                text_x, text_y = 10, 10 + index * 26
            frame = draw_text(frame, " | ".join(labels), (text_x, text_y), font)

    return frame


def main():
    args = parse_args()

    video_path = Path(args.video).expanduser()
    json_path = Path(args.json_path).expanduser()
    output_dir = Path(args.output).expanduser()

    if not video_path.is_file():
        raise FileNotFoundError(f"输入视频不存在：{video_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"JSON 文件不存在：{json_path}")
    if args.start_frame < 0:
        raise ValueError("--start-frame 不能小于 0")
    if args.end_frame != -1 and args.end_frame < args.start_frame:
        raise ValueError("--end-frame 必须大于或等于 --start-frame，或设置为 -1")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_path.stem}_track.mp4"

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"输出文件已存在：{output_path}\n如需覆盖，请增加 --overwrite"
        )

    data = load_json(json_path)
    frame_map = get_frame_map(data)
    if not frame_map:
        raise RuntimeError(
            "JSON 中没有找到有效的 frames 标注。请确认 JSON 是否为本工具支持的标注格式。"
        )

    temp_dir = make_ascii_temp_dir()
    cap = None
    input_copy = None
    writer = None
    temp_output = temp_dir / f"cataract_track_{uuid.uuid4().hex}.mp4"

    try:
        cap, input_copy = open_video_unicode(video_path, temp_dir)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            raise RuntimeError("无法读取视频宽高。")

        if total_frames > 0 and args.start_frame >= total_frames:
            raise ValueError(
                f"起始帧 {args.start_frame} 超出视频总帧数 {total_frames}。"
            )

        actual_end = args.end_frame
        if actual_end == -1:
            actual_end = total_frames - 1 if total_frames > 0 else None
        elif total_frames > 0:
            actual_end = min(actual_end, total_frames - 1)

        fourcc_text = args.fourcc
        if len(fourcc_text) != 4:
            raise ValueError("--fourcc 必须是 4 个字符，例如 mp4v 或 avc1。")
        fourcc = cv2.VideoWriter_fourcc(*fourcc_text)

        writer = cv2.VideoWriter(
            str(temp_output),
            cv2.CAP_FFMPEG,
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError(
                f"无法创建输出视频临时文件：{temp_output}\n"
                "请尝试 --fourcc avc1，或确认 OpenCV 的 FFmpeg 支持正常。"
            )

        font = choose_chinese_font(22)

        # 顺序读取到起始帧，确保帧号与 JSON 的 frame_index 对齐。
        frame_index = 0
        written_frames = 0
        annotated_frames = 0
        total_instances = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index < args.start_frame:
                frame_index += 1
                continue

            if actual_end is not None and frame_index > actual_end:
                break

            frame_obj = frame_map.get(frame_index)
            if frame_obj is not None:
                instances = get_instances(frame_obj)
                if instances:
                    frame = draw_instances(frame, instances, args, font)
                    annotated_frames += 1
                    total_instances += len(instances)

            writer.write(frame)
            written_frames += 1

            if written_frames % 300 == 0:
                print(
                    f"\r已处理 {frame_index} 帧，已写入 {written_frames} 帧...",
                    end="",
                    flush=True
                )

            frame_index += 1

        print()
        writer.release()
        writer = None
        cap.release()
        cap = None

        if written_frames == 0:
            raise RuntimeError("没有写入任何视频帧，请检查起始帧和视频内容。")
        if not temp_output.is_file() or temp_output.stat().st_size == 0:
            raise RuntimeError("输出临时视频不存在或大小为 0，视频编码可能失败。")

        # shutil.move / os.replace 支持 Windows 中文目标路径。
        if output_path.exists() and args.overwrite:
            output_path.unlink()
        shutil.move(str(temp_output), str(output_path))

        print("视频导出完成")
        print(f"输出文件：{output_path}")
        print(f"写入帧数：{written_frames}")
        print(f"包含标注的帧数：{annotated_frames}")
        print(f"绘制的切口实例数：{total_instances}")
        print(f"处理范围：{args.start_frame} 至 {frame_index - 1}（0-based）")

    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if input_copy is not None:
            try:
                input_copy.unlink(missing_ok=True)
            except Exception:
                pass
        if temp_output.exists():
            try:
                temp_output.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        sys.exit(1)
