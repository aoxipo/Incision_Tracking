#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
白内障手术视频标注与质量评价工具 V3.0

相对 V2.2 的主要改动：
1. 切口空间标注只保留“矩形框”：
   - 不再单独标注中心点；中心点 = 矩形中心 (cx, cy)，画在框内并显示坐标，随框自动更新。
   - 鼠标：空白处拖动=新建框；框内拖动=移动；拖 8 个角/边控制点=缩放；单击=选中；右键=快捷菜单。
2. 兼容 AI 推理产出的格式（frames 为数组，含 frame_index / video_info / phase_scores / total_score），
   同时兼容 V2.x 的旧格式（frames 为以帧号为键的字典，incision 单对象或 incisions 数组）。
   保存时写回同一路径，未识别的字段原样保留。
3. 标签反打后的人工校正工具：
   - 撤销/重做（Ctrl+Z / Ctrl+Y）、复制框到下一帧 / 下一已标帧、删除当前框、
     删除其前一帧 / 后一帧的框（快速剔除 AI 误检帧）、清空本帧、一键恢复上一帧为更早一帧的框；
   - 空帧导航会自动跳到下一个带框的标注帧；可勾选“跳转时跳过已确认框”做质检巡检；
   - 本帧“标记标注有效”用于记录人工确认进度（annotation_quality.is_valid）；
   - AI 低置信度框（model_confidence < LOW_CONFIDENCE）以橙色显示并提示；
   - 按帧自动套用阶段记录（phase），避免 AI 阶段名与 PHASES 不一致；
   - “全片重做推理”/“单帧重做推理”：调用 draw_cataract_json_on_video.py 中的快速推理命令，对指定帧区间重新推理并合并回标注。

安装 / 启动：
    pip install opencv-python pillow
    python cataract_surgery_annotator.py

标注文件位置：优先使用视频同级目录的“标注/”子目录，若不存在则与视频同目录；文件名 <视频名>_标注.json。
"""

import copy
import json
import os
import re
import shlex
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk


# 显示模式：修改文件顶部 UI_MODE = "simple" / "advanced"，全局切换简版与高级版。
UI_MODE = "simple"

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

VISIBILITY = ["清晰可见", "部分可见", "完全不可见", "超出视野", "无法判断"]
LOCATION_SOURCE = ["直接观察", "根据历史信息推断", "未知"]
OCCLUSION_KEYS = [
    ("液体或液膜", "液体或液膜"),
    ("器械遮挡", "器械遮挡"),
    ("组织形变", "组织形变"),
    ("出血", "出血"),
    ("反光或眩光", "反光或眩光"),
    ("其他", "其他"),
]
EVENT_TYPES = [
    "操作不规范", "器械控制异常", "不必要的重复操作", "组织损伤或疑似损伤",
    "非预期操作中断", "操作路径或位置偏差", "其他异常"
]
SEVERITIES = ["轻微", "一般", "较严重", "严重", "待医生判断"]

# 低于该置信度的 AI 框以橙色提示“待确认”。
LOW_CONFIDENCE = 0.5
DEFAULT_SCHEMA_VERSION = "2.1"
ANNOTATION_SUBDIR = "标注"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v", ".mpg", ".mpeg", ".ts"}
# draw_cataract_json_on_video.py 中用于演示的框颜色：索引 0 为 (0,220,0) BGR。
DEMO_BOX_COLOR_BGR = (0, 220, 0)
HANDLE_CURSORS = {
    "nw": "size_nw_se", "se": "size_nw_se", "ne": "size_ne_sw", "sw": "size_ne_sw",
    "n": "sb_v_double_arrow", "s": "sb_v_double_arrow",
    "e": "sb_h_double_arrow", "w": "sb_h_double_arrow",
}


# ----------------------------- 基础工具 -----------------------------
def seconds_to_text(seconds):
    seconds = max(0.0, float(seconds))
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"
    return f"{m:02d}:{s:02d}.{milli:03d}"


def text_to_seconds(value):
    """接受 秒、分:秒 或 时:分:秒.毫秒。"""
    value = str(value).strip()
    if not value:
        raise ValueError("时间不能为空")
    parts = value.split(":")
    if len(parts) == 1:
        result = float(parts[0])
    elif len(parts) == 2:
        result = float(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        result = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    else:
        raise ValueError("时间格式应为 秒、分:秒 或 时:分:秒")
    if result < 0:
        raise ValueError("时间不能为负数")
    return result


def as_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_box(box):
    """规整 [x1,y1,x2,y2] 为左上/右下，非法返回 None。"""
    if not box or len(box) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
    except (TypeError, ValueError):
        return None
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def box_center(box):
    box = normalize_box(box)
    if box is None:
        return None
    return [round((box[0] + box[2]) / 2.0, 1), round((box[1] + box[3]) / 2.0, 1)]


def refresh_center(inc):
    """中心点字段始终由矩形推导，避免两者不一致。"""
    if isinstance(inc, dict):
        inc["center"] = box_center(inc.get("bbox"))
    return inc


def new_incision(box=None, index=1, **extra):
    inc = {
        "id": f"切口_{index:03d}",
        "center": None,
        "bbox": normalize_box(box),
        "contour": None,
        "visibility_state": "清晰可见",
        "location_source": "直接观察",
        "annotator_confidence": None,
        "annotation_source": "人工标注",
        "model_confidence": None,
        "model_class_id": None,
    }
    inc.update(extra)
    return refresh_center(inc)


COPYABLE_FIELDS = ("id", "contour", "visibility_state", "location_source", "annotator_confidence",
                   "annotation_source", "model_confidence", "model_class_id", "direction")


def normalize_incision(raw, index=1):
    if not isinstance(raw, dict):
        return new_incision(index=index)
    inc = new_incision(index=index)
    for key in COPYABLE_FIELDS:
        if key in raw:
            inc[key] = raw[key]
    inc["bbox"] = normalize_box(raw.get("bbox"))
    center = raw.get("center")
    if inc["bbox"] is None and isinstance(center, (list, tuple)) and len(center) >= 2:
        # 仅有点标记的旧数据：默认 100×100 的框，便于人工校正。
        cx, cy = as_float(center[0], 0.0) or 0.0, as_float(center[1], 0.0) or 0.0
        inc["bbox"] = normalize_box([cx - 50, cy - 50, cx + 50, cy + 50])
    if not inc.get("id"):
        inc["id"] = f"切口_{index:03d}"
    if "annotation_source" not in raw:
        inc["annotation_source"] = "人工标注"
    return refresh_center(inc)


def empty_phase_scores():
    return {name: None for name in PHASES}


def merge_phase_scores(raw):
    scores = empty_phase_scores()
    if isinstance(raw, dict):
        for name in PHASES:
            if raw.get(name) is not None:
                scores[name] = as_float(raw.get(name))
        for name, value in raw.items():
            if name not in scores and value is not None:
                scores[name] = as_float(value)
    return scores


def extract_tool_command(path):
    """从推理脚本里读取 INFERENCE_COMMAND / COMMAND 模板。

    模板可用占位符：{video} {start} {end} {output} {output_dir}，示例：
        INFERENCE_COMMAND = r'python infer_cataract.py --video "{video}" --start {start} --end {end} --output "{output}"'
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None, None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("INFERENCE_COMMAND", "COMMAND")) and "=" in stripped:
            value = stripped.split("=", 1)[1].strip()
            value = value.strip(" '\"").strip()
            if value:
                return value, path
    return None, None


def locate_inference_script(folder):
    for name in ("infer_cataract.py", "infer_eye.py", "inference.py"):
        cand = Path(folder) / name
        if cand.is_file():
            return cand
    return None


def fetch_video_info(path):
    """只读取视频头，返回 (fps, total_frames, width, height)。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    info = (cap.get(cv2.CAP_PROP_FPS) or 0.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0,
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


class CataractAnnotator:
    def __init__(self, root):
        self.root = root
        self.root.title("白内障手术视频标注与质量评价系统 V3.0")
        self.root.geometry("1620x1000")
        self.root.minsize(1200, 800)

        # 视频
        self.cap = None
        self.video_path = None
        self.fps = 0.0
        self.total_frames = 0
        self.width = self.height = 0
        self.video_meta = {}

        # 标注文件
        self.output_path = None
        self.source_format = "array"     # array=新格式（frames 数组），dict=V2.x 旧格式
        self.saved_payload = {}          # 原文件内容，保存时保留未知字段
        self.annotations = {}            # {帧号(int): 规整后的帧记录}
        self.phases = []
        self.events = []
        self.phase_scores = empty_phase_scores()
        self.manual_phase_scores = {}    # 用户编辑过的评分（优先级高于文件）
        self.manual_total_score = None
        self.dirty = False

        # 当前帧
        self.frame_id = 0
        self.current_bgr = None
        self.tk_image = None
        self.scale = 1.0
        self.offset_x = self.offset_y = 0
        self.canvas_w, self.canvas_h = 1000, 680
        self.incision_items = []
        self.selected_incision_index = None
        self.loading_controls = False
        self.loaded_frame_key = None

        # 交互状态
        self.drag_mode = None            # new / move / resize
        self.drag_start = None
        self.drag_orig_box = None
        self.resize_handle = None
        self.drag_moved = False
        self.undo_stack = []
        self.redo_stack = []
        self.clipboard_incision = None   # Ctrl+C 复制的切口（跨帧粘贴用）
        self._suppress_commit = False    # 切换/替换标注数据时，禁止把旧界面内容写回新数据

        # 变量
        self.visibility_var = tk.StringVar(value="清晰可见")
        self.phase_var = tk.StringVar(value=PHASES[0])
        self.source_var = tk.StringVar(value="直接观察")
        self.confidence_var = tk.StringVar(value="")
        self.note_var = tk.StringVar()
        self.mark_valid_var = tk.BooleanVar(value=False)
        self.auto_phase_var = tk.BooleanVar(value=True)
        self.skip_reviewed_var = tk.BooleanVar(value=False)
        self.sparse_nav_var = tk.BooleanVar(value=True)
        self.show_bbox_var = tk.BooleanVar(value=True)
        self.show_center_var = tk.BooleanVar(value=True)
        self.show_center_text_var = tk.BooleanVar(value=True)
        self.show_other_var = tk.BooleanVar(value=True)
        self.show_low_conf_var = tk.BooleanVar(value=True)
        self.frame_entry_var = tk.StringVar(value="0")
        self.occlusion_vars = {key: tk.BooleanVar(value=False) for key, _ in OCCLUSION_KEYS}
        self.video_info_var = tk.StringVar(value="尚未加载视频")
        self.file_info_var = tk.StringVar(value="尚未加载标注文件")
        self.clipboard_info_var = tk.StringVar(value="剪贴板：空")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._bind_keys()

    # ============================ 界面 ============================
    def _bind_keys(self):
        for seq, delta in (("<Left>", -1), ("<Right>", 1), ("<Prior>", -30), ("<Next>", 30)):
            self.root.bind(seq, lambda e, d=delta: self.step_frame(d))
        self.root.bind("<Control-s>", lambda e: self.save_json())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-y>", lambda e: self.redo())
        # 跨帧复制选中的切口：Ctrl+C 复制、Ctrl+V 粘贴到当前帧
        for seq in ("<Control-c>", "<Control-C>"):
            self.root.bind(seq, self.copy_selected_incision)
        for seq in ("<Control-v>", "<Control-V>"):
            self.root.bind(seq, self.paste_incision)
        # 删除当前框：Backspace / Delete（文本框内编辑文字时不截取）
        self.root.bind("<BackSpace>", self.on_shortcut_delete)
        self.root.bind("<Delete>", self.on_shortcut_delete)
        # 鼠标滚轮兜底：焦点不在画布上（例如刚点击过按钮）时，滚轮同样用于切换帧，
        # 但右侧滚动面板内仍保持原滚动行为。
        self.root.bind_all("<MouseWheel>", self.on_wheel_frame, add="+")
        self.root.bind_all("<Button-4>", self.on_wheel_frame, add="+")
        self.root.bind_all("<Button-5>", self.on_wheel_frame, add="+")

    def on_wheel_frame(self, event=None):
        """滚轮向上=上一帧，向下=下一帧；按住 Shift 改为每次 10 帧，Ctrl 为 1 秒。"""
        if self.cap is None:
            return None
        widget = getattr(event, "widget", None)
        if self._inside_right_panel(widget):
            return None          # 交给右侧面板自身的滚动处理
        if self._is_text_input(widget) or isinstance(widget, (tk.Listbox, ttk.Treeview)):
            return None          # 列表/表格/输入框保留自身滚动行为
        num = getattr(event, "num", None)
        if num == 4:
            steps = 1
        elif num == 5:
            steps = -1
        else:
            delta = getattr(event, "delta", 0)
            if not delta:
                return None
            steps = -1 if delta > 0 else 1
            # print(delta)
        # state = getattr(event, "state", 0) or 0
        # print(steps)
        self.step_frame(steps)

        # if state & 0x0004:       # Shift：每次 10 帧
        #     self.step_frame(steps * 10)
        # elif state & 0x0008:     # Ctrl：每次 1 秒
        #     self.step_seconds(steps)
        # else:
        #     self.step_frame(steps)

        return "break"

    def _inside_right_panel(self, widget):
        """判断控件是否位于右侧可滚动面板内（那里滚轮用于滚动内容）。"""
        panel = getattr(self, "right_scroll_canvas", None)
        while widget is not None:
            if widget is panel:
                return True
            widget = getattr(widget, "master", None)
        return False

    def on_shortcut_delete(self, event=None):
        """快捷键删除当前选中的框；在输入框/文本框中仍保留原删除文字功能。"""
        widget = getattr(event, "widget", None) if event is not None else self.root.focus_get()
        if self._is_text_input(widget):
            return None
        self.delete_incision()
        return "break"

    @staticmethod
    def _is_text_input(widget):
        text_types = (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)
        spin_types = tuple(t for t in (getattr(tk, "Spinbox", None), getattr(ttk, "Spinbox", None)) if t)
        return isinstance(widget, text_types + spin_types)

    def _save_pack(self, widget):
        try:
            info = widget.pack_info()
            widget._saved_pack_info = {k: v for k, v in info.items() if k != "in"}
        except Exception:
            widget._saved_pack_info = {}
        return widget

    def _advanced_pack(self, widget, mode_group=False, **pack_args):
        widget.pack(**pack_args)
        self._save_pack(widget)
        if not hasattr(self, "advanced_widgets"):
            self.advanced_widgets = []
            self.advanced_mode_widgets = []
        (self.advanced_mode_widgets if mode_group else self.advanced_widgets).append(widget)
        return widget

    def _apply_ui_mode(self):
        advanced = UI_MODE.lower() == "advanced"
        for widget in getattr(self, "advanced_widgets", []):
            if advanced:
                widget.pack(**widget._saved_pack_info)
            else:
                widget.pack_forget()
        for widget in getattr(self, "advanced_mode_widgets", []):
            if advanced:
                widget.pack(**widget._saved_pack_info)
            else:
                widget.pack_forget()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        ttk.Button(top, text="打开手术视频", command=self.open_video).pack(side="left")
        ttk.Button(top, text="打开标注文件", command=self.open_json).pack(side="left", padx=5)
        ttk.Button(top, text="重新加载标注", command=self.reload_json).pack(side="left")
        ttk.Button(top, text="保存全部标注", command=self.save_json).pack(side="left", padx=5)
        ttk.Label(top, textvariable=self.video_info_var).pack(side="left", padx=(14, 0))
        ttk.Label(top, textvariable=self.file_info_var, foreground="#606060").pack(side="left", padx=(14, 0))

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=6, pady=(0, 2))
        self.frame_tab = ttk.Frame(self.tabs)
        self.phase_tab = ttk.Frame(self.tabs, padding=10)
        self.event_tab = ttk.Frame(self.tabs, padding=10)
        self.summary_tab = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(self.frame_tab, text="视频与切口框标注")
        self.tabs.add(self.phase_tab, text="手术阶段与评分")
        self.tabs.add(self.event_tab, text="异常事件标注")
        self.tabs.add(self.summary_tab, text="综合评价")

        self._build_frame_tab()
        self._build_phase_tab()
        self._build_event_tab()
        self._build_summary_tab()
        self._apply_ui_mode()

        self.status = ttk.Label(
            self.root, relief="sunken", anchor="w",
            text="快捷键：←/→ 单帧，PgUp/PgDn 前后30帧，Ctrl+S 保存，Ctrl+Z 撤销，Ctrl+Y 重做，"
                 "Backspace/Delete 删除当前框，Ctrl+C 复制选中切口、Ctrl+V 粘贴到当前帧。"
                 "  鼠标：空白处拖动新建框；框内拖动移动；拖角/边缩放；单击选中；右键菜单。")
        self.status.pack(fill="x", side="bottom")

    def _build_frame_tab(self):
        main = ttk.Frame(self.frame_tab, padding=6)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(left, bg="#202020", width=1000, height=680,
                                highlightthickness=1, highlightbackground="#555", cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.canvas.bind("<Motion>", self.on_canvas_motion)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        # 鼠标滚轮：上下滚动切换上一帧 / 下一帧（Windows / macOS 用 <MouseWheel>，Linux 用 Button-4/5）
        self.canvas.bind("<MouseWheel>", self.on_wheel_frame)
        self.canvas.bind("<Button-4>", self.on_wheel_frame)
        self.canvas.bind("<Button-5>", self.on_wheel_frame)
        self.canvas.bind("<Enter>", lambda e: self.canvas.focus_set())

        nav = ttk.Frame(left, padding=3)
        nav.pack(fill="x")
        for text, cmd in (("第一帧", lambda: self.goto_frame(0)),
                          ("-30秒", lambda: self.step_seconds(-30)),
                          ("-1秒", lambda: self.step_seconds(-1)),
                          ("上一帧", lambda: self.step_frame(-1)),
                          ("下一帧", lambda: self.step_frame(1)),
                          ("+1秒", lambda: self.step_seconds(1)),
                          ("+30秒", lambda: self.step_seconds(30))):
            ttk.Button(nav, text=text, command=cmd, width=7).pack(side="left", padx=1)
        ttk.Label(nav, text="帧号：").pack(side="left", padx=(10, 2))
        ttk.Entry(nav, textvariable=self.frame_entry_var, width=8).pack(side="left")
        ttk.Button(nav, text="跳转", command=self.goto_entry).pack(side="left", padx=2)
        self.frame_info = ttk.Label(nav, text="帧号：-")
        self.frame_info.pack(side="right")

        tools1 = ttk.Frame(left, padding=(3, 0))
        tools1.pack(fill="x")
        for text, cmd in (("恢复上一帧为更早的框", self.restore_prev_frame_from_earlier),
                          ("单帧重做推理", self.rerun_inference_single_frame),
                          ("全片重做推理", self.rerun_inference_all)):
            ttk.Button(tools1, text=text, command=cmd).pack(side="left", padx=1)

        progress = ttk.Frame(left, padding=(3, 3, 3, 3))
        progress.pack(fill="x")
        self.progress_label = ttk.Label(progress, text="校正进度：-")
        self.progress_label.pack(side="left")
        self.progress_bar = ttk.Progressbar(progress, mode="determinate")
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Checkbutton(progress, text="跳转时跳过已确认框", variable=self.skip_reviewed_var).pack(side="left", padx=(0, 6))
        ttk.Checkbutton(progress, text="空帧自动跳转", variable=self.sparse_nav_var).pack(side="left")

        # 右侧可滚动面板
        right_shell = ttk.Frame(main, width=390)
        right_shell.pack(side="right", fill="y")
        right_shell.pack_propagate(False)
        right_canvas = tk.Canvas(right_shell, highlightthickness=0, width=370)
        self.right_scroll_canvas = right_canvas      # 供滚轮逻辑判断“是否在右侧面板内”
        right_scrollbar = ttk.Scrollbar(right_shell, orient="vertical", command=right_canvas.yview)
        right_canvas.configure(yscrollcommand=right_scrollbar.set)
        right_scrollbar.pack(side="right", fill="y")
        right_canvas.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(right_canvas, padding=(10, 0, 8, 0))
        right_window = right_canvas.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>", lambda e: right_canvas.configure(scrollregion=right_canvas.bbox("all")))
        right_canvas.bind("<Configure>", lambda e: right_canvas.itemconfigure(right_window, width=e.width))

        def _on_wheel(event):
            # 右侧面板内的滚轮只滚动面板内容，不切换帧。
            if getattr(event, "delta", 0):
                right_canvas.yview_scroll(int(-event.delta / 120), "units")
            elif getattr(event, "num", None) == 4:
                right_canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                right_canvas.yview_scroll(1, "units")
            return "break"

        # 不再使用 bind_all 全局接管：焦点移到其它控件（例如右侧按钮）时，全局绑定会残留，
        # 导致滚轮被当成“滚动右侧面板”而看起来没反应。确认事件确实发生在右栏内才处理。
        def _bind_wheel(widget):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(seq, _on_wheel)

        def _bind_wheel_recursive(widget):
            try:
                _bind_wheel(widget)
                for child in widget.winfo_children():
                    _bind_wheel_recursive(child)
            except tk.TclError:
                pass

        _bind_wheel(right_canvas)
        _bind_wheel_recursive(right)
        # 面板动态新增的子控件也把滚轮交给面板滚动，避免被当成“切换帧”。
        right.bind("<Map>", lambda e: _bind_wheel(e.widget), add="+")

        ttk.Label(right, text="切口矩形框", font=("", 12, "bold")).pack(anchor="w", pady=(0, 3))

        # 框操作区：新建/居中 + 复制 + 删除 + 撤销重做，紧凑网格排列。
        actions = ttk.LabelFrame(right, text="框操作", padding=(6, 2, 6, 4))
        actions.pack(fill="x")
        for col in (0, 1):
            actions.columnconfigure(col, weight=1, uniform="btn")
        btn_rows = (
            (("新建矩形框", self.add_box_at_center),
             ("移到画面中心", self.center_current_box)),
            (("复制 Ctrl+C", self.copy_selected_incision),
             ("粘贴 Ctrl+V", self.paste_incision)),
            (("复制到下一帧", self.copy_to_next_frame),
             ("复制到下一已标帧", self.copy_to_next_annotated_frame)),
            (("删除当前框", self.delete_incision),
             ("删除前一帧的框", self.delete_prev_frame_box)),
            (("删除后一帧的框", self.delete_next_frame_box),
             ("清空本帧框", self.clear_frame_boxes)),
            (("撤销 Ctrl+Z", self.undo),
             ("重做 Ctrl+Y", self.redo)),
        )
        for row, pair in enumerate(btn_rows):
            for col, (text, cmd) in enumerate(pair):
                ttk.Button(actions, text=text, command=cmd, width=13).grid(
                    row=row, column=col, sticky="ew", padx=1, pady=1)
        ttk.Label(actions, textvariable=self.clipboard_info_var, foreground="#0050A0",
                  wraplength=330).grid(row=len(btn_rows), column=0, columnspan=2, sticky="w", pady=(3, 0))

        ttk.Label(right, text="本帧切口框（双击项可查看坐标；红=未绘制 橙=AI低置信度 灰=非清晰可见）",
                  wraplength=340).pack(anchor="w", pady=(8, 0))
        list_frame = ttk.Frame(right)
        list_frame.pack(fill="x", pady=2)
        self.incision_listbox = tk.Listbox(list_frame, height=4, exportselection=False,
                                           activestyle="dotbox", selectmode=tk.SINGLE)
        list_sb = ttk.Scrollbar(list_frame, orient="vertical", command=self.incision_listbox.yview)
        self.incision_listbox.configure(yscrollcommand=list_sb.set)
        self.incision_listbox.pack(side="left", fill="both", expand=True)
        list_sb.pack(side="right", fill="y")
        self.incision_listbox.bind("<<ListboxSelect>>", self.on_incision_select)
        self.incision_listbox.bind("<Double-Button-1>", self.on_incision_double_click)
        ttk.Label(right, text="中心点 = 矩形中心 (cx, cy)，自动显示在框内，无需单独标注。",
                  wraplength=340, foreground="#555").pack(anchor="w")

        ttk.Separator(right).pack(fill="x", pady=6)
        ttk.Label(right, text="当前框属性", font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(right, text="切口可见状态").pack(anchor="w", pady=(4, 0))
        self.visibility_combo = ttk.Combobox(right, textvariable=self.visibility_var, values=VISIBILITY, state="readonly")
        self.visibility_combo.pack(fill="x", pady=3)
        self.visibility_combo.bind("<<ComboboxSelected>>", lambda e: self.mark_dirty())
        self._advanced_pack(ttk.Label(right, text="切口位置来源"), anchor="w", pady=(6, 0))
        self.source_combo = ttk.Combobox(right, textvariable=self.source_var, values=LOCATION_SOURCE, state="readonly")
        self._advanced_pack(self.source_combo, fill="x", pady=3)
        self.source_combo.bind("<<ComboboxSelected>>", lambda e: self.mark_dirty())
        self._advanced_pack(ttk.Label(right, text="人工标注可信度（0～1）"), anchor="w", pady=(6, 0))
        self._advanced_pack(ttk.Entry(right, textvariable=self.confidence_var), fill="x", pady=3)
        self.confidence_var.trace_add("write", lambda *_: self.mark_dirty(record_history=False))

        ttk.Separator(right).pack(fill="x", pady=6)
        ttk.Label(right, text="当前帧", font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(right, text="当前手术阶段").pack(anchor="w", pady=(4, 0))
        self.phase_combo = ttk.Combobox(right, textvariable=self.phase_var, values=PHASES, state="readonly")
        self.phase_combo.pack(fill="x", pady=3)
        self.phase_combo.bind("<<ComboboxSelected>>", self.on_frame_phase_changed)
        ttk.Checkbutton(right, text="按阶段时间自动套用本帧阶段（推荐）", variable=self.auto_phase_var,
                        command=self._apply_auto_phase).pack(anchor="w")
        ttk.Checkbutton(right, text="标记本帧标注有效（人工已确认）", variable=self.mark_valid_var,
                        command=self._on_valid_toggle).pack(anchor="w", pady=(4, 0))
        self._advanced_pack(ttk.Label(right, text="遮挡原因（可多选）"), anchor="w", pady=(6, 2))
        for key, label in OCCLUSION_KEYS:
            self._advanced_pack(ttk.Checkbutton(right, text=label, variable=self.occlusion_vars[key],
                                                command=self.mark_dirty), anchor="w")
        ttk.Label(right, text="本帧备注").pack(anchor="w", pady=(6, 0))
        ttk.Entry(right, textvariable=self.note_var).pack(fill="x", pady=3)
        self.note_var.trace_add("write", lambda *_: self.mark_dirty(record_history=False))

        ttk.Separator(right).pack(fill="x", pady=6)
        ttk.Label(right, text="叠加显示", font=("", 10, "bold")).pack(anchor="w")
        for text, var, cmd in (
                ("矩形框", self.show_bbox_var, self.render),
                ("框内中心点十字", self.show_center_var, self.render),
                ("中心点坐标文字", self.show_center_text_var, self.render),
                ("非清晰可见框（灰）", self.show_other_var, self.render),
                ("AI 低置信度标记", self.show_low_conf_var, self.render)):
            ttk.Checkbutton(right, text=text, variable=var, command=cmd).pack(anchor="w")

        ttk.Label(right, text="当前帧探测/标注摘要", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        self.frame_summary = tk.Text(right, height=9, width=40, state="disabled", wrap="word")
        self.frame_summary.pack(fill="both", expand=True, pady=4)

    def _build_phase_tab(self):
        left = ttk.LabelFrame(self.phase_tab, text="手术阶段时间范围", padding=8)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        cols = ("阶段", "开始时间", "结束时间", "评分", "评价")
        self.phase_tree = ttk.Treeview(left, columns=cols, show="headings", height=18)
        for c, w in zip(cols, [180, 115, 115, 70, 300]):
            self.phase_tree.heading(c, text=c)
            self.phase_tree.column(c, width=w, anchor="center" if c != "评价" else "w")
        self.phase_tree.pack(fill="both", expand=True)
        self.phase_tree.bind("<<TreeviewSelect>>", self.on_phase_select)
        ttk.Button(left, text="跳转到选中阶段开始位置", command=self.goto_phase_start).pack(anchor="w", pady=(6, 0))
        ttk.Button(left, text="按阶段时间线重写全部帧的阶段", command=self.apply_timeline_to_frames).pack(anchor="w", pady=3)

        right = ttk.LabelFrame(self.phase_tab, text="阶段信息与人工评分", padding=10)
        right.pack(side="right", fill="y")
        right.configure(width=390)
        right.pack_propagate(False)
        self.phase_name_var = tk.StringVar(value=PHASES[0])
        self.phase_start_var = tk.StringVar()
        self.phase_end_var = tk.StringVar()
        self.phase_score_var = tk.StringVar()
        self.phase_comment_var = tk.StringVar()
        self._phase_end_auto = True
        self._phase_start_trace_guard = False
        ttk.Label(right, text="阶段名称").pack(anchor="w")
        self.phase_name_combo = ttk.Combobox(right, textvariable=self.phase_name_var, values=PHASES, state="readonly")
        self.phase_name_combo.pack(fill="x", pady=3)
        ttk.Label(right, text="开始时间（时:分:秒.毫秒 或 秒）").pack(anchor="w", pady=(8, 0))
        ttk.Entry(right, textvariable=self.phase_start_var).pack(fill="x", pady=3)
        ttk.Button(right, text="将当前视频位置设为开始时间",
                   command=lambda: self.set_time_from_current(self.phase_start_var)).pack(fill="x")
        ttk.Label(right, text="结束时间").pack(anchor="w", pady=(8, 0))
        ttk.Entry(right, textvariable=self.phase_end_var).pack(fill="x", pady=3)
        ttk.Button(right, text="将当前视频位置设为结束时间",
                   command=lambda: self.set_time_from_current(self.phase_end_var)).pack(fill="x")
        ttk.Label(right, text="阶段评分（0～100，由医生填写）").pack(anchor="w", pady=(10, 0))
        ttk.Entry(right, textvariable=self.phase_score_var).pack(fill="x", pady=3)
        self._advanced_pack(ttk.Label(right, text="医生评价或评分依据"), anchor="w", pady=(8, 0))
        self._advanced_pack(ttk.Entry(right, textvariable=self.phase_comment_var), fill="x", pady=3)
        ttk.Button(right, text="新增 / 更新阶段记录", command=self.upsert_phase).pack(fill="x", pady=(12, 4))
        ttk.Button(right, text="删除选中的阶段记录", command=self.delete_phase).pack(fill="x", pady=3)
        ttk.Button(right, text="清空阶段编辑框", command=self.clear_phase_editor).pack(fill="x", pady=3)
        ttk.Label(right, text="说明：阶段时间由标注人员确定；评分由医生人工填写。", wraplength=340).pack(anchor="w", pady=(12, 0))
        self.phase_start_var.trace_add("write", self._on_phase_start_changed)
        self.phase_end_var.trace_add("write", self._on_phase_end_manual_change)

    def _build_event_tab(self):
        left = ttk.LabelFrame(self.event_tab, text="异常事件列表", padding=8)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        cols = ("所属阶段", "开始时间", "结束时间", "异常类型", "严重程度", "是否纠正")
        self.event_tree = ttk.Treeview(left, columns=cols, show="headings", height=20)
        for c, w in zip(cols, [150, 115, 115, 180, 100, 90]):
            self.event_tree.heading(c, text=c)
            self.event_tree.column(c, width=w, anchor="center")
        self.event_tree.pack(fill="both", expand=True)
        self.event_tree.bind("<<TreeviewSelect>>", self.on_event_select)
        ttk.Button(left, text="跳转到选中事件开始位置", command=self.goto_event_start).pack(anchor="w", pady=(6, 0))

        right = ttk.LabelFrame(self.event_tab, text="异常事件信息", padding=10)
        right.pack(side="right", fill="y")
        right.configure(width=390)
        right.pack_propagate(False)
        self.event_phase_var = tk.StringVar(value=PHASES[0])
        self.event_start_var = tk.StringVar()
        self.event_end_var = tk.StringVar()
        self.event_type_var = tk.StringVar(value=EVENT_TYPES[0])
        self.event_severity_var = tk.StringVar(value="一般")
        self.event_corrected_var = tk.StringVar(value="是")
        self.event_impact_var = tk.StringVar(value="无法判断")
        self.event_note_var = tk.StringVar()
        ttk.Label(right, text="所属手术阶段").pack(anchor="w")
        ttk.Combobox(right, textvariable=self.event_phase_var, values=PHASES, state="readonly").pack(fill="x", pady=3)
        ttk.Label(right, text="异常开始时间").pack(anchor="w", pady=(8, 0))
        ttk.Entry(right, textvariable=self.event_start_var).pack(fill="x", pady=3)
        ttk.Button(right, text="使用当前视频位置作为开始时间",
                   command=lambda: self.set_time_from_current(self.event_start_var)).pack(fill="x")
        ttk.Label(right, text="异常结束时间").pack(anchor="w", pady=(8, 0))
        ttk.Entry(right, textvariable=self.event_end_var).pack(fill="x", pady=3)
        ttk.Button(right, text="使用当前视频位置作为结束时间",
                   command=lambda: self.set_time_from_current(self.event_end_var)).pack(fill="x")
        ttk.Label(right, text="异常类型").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(right, textvariable=self.event_type_var, values=EVENT_TYPES, state="readonly").pack(fill="x", pady=3)
        ttk.Label(right, text="严重程度（由医生判断）").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(right, textvariable=self.event_severity_var, values=SEVERITIES, state="readonly").pack(fill="x", pady=3)
        ttk.Label(right, text="是否得到纠正").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(right, textvariable=self.event_corrected_var, values=["是", "否", "不适用", "无法判断"],
                     state="readonly").pack(fill="x", pady=3)
        ttk.Label(right, text="对手术结果的影响").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(right, textvariable=self.event_impact_var,
                     values=["无明显影响", "可能有影响", "明确有影响", "无法判断"], state="readonly").pack(fill="x", pady=3)
        ttk.Label(right, text="事件描述 / 医生备注").pack(anchor="w", pady=(8, 0))
        ttk.Entry(right, textvariable=self.event_note_var).pack(fill="x", pady=3)
        ttk.Button(right, text="新增 / 更新异常事件", command=self.upsert_event).pack(fill="x", pady=(12, 4))
        ttk.Button(right, text="删除选中的异常事件", command=self.delete_event).pack(fill="x", pady=3)
        ttk.Button(right, text="清空事件编辑框", command=self.clear_event_editor).pack(fill="x", pady=3)

    def _build_summary_tab(self):
        top = ttk.Frame(self.summary_tab)
        top.pack(fill="x", pady=(0, 10))
        self.total_score_label = ttk.Label(top, text="综合得分：尚未评分", font=("", 18, "bold"))
        self.total_score_label.pack(side="left")
        ttk.Label(top, text="计算方式：已评分阶段的算术平均").pack(side="left", padx=20)
        self.summary_text = tk.Text(self.summary_tab, wrap="word", height=25)
        self.summary_text.pack(fill="both", expand=True)
        ttk.Button(self.summary_tab, text="刷新综合评价", command=self.refresh_summary).pack(anchor="e", pady=6)

    # ======================== 视频与标注文件 ========================
    def open_video(self):
        path = filedialog.askopenfilename(
            title="选择白内障手术视频",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.m4v"), ("所有文件", "*.*")])
        if not path:
            return
        self._load_video(path)

    def _load_video(self, path, json_path=None):
        """加载视频；有对应标注文件（或 json_path）则一起加载；否则自动识别 AI 预标注。"""
        info = fetch_video_info(path)
        if not info or info[2] <= 0:
            messagebox.showerror("打开失败", "无法打开视频文件。")
            return False
        self._close_cap()
        self.cap = cv2.VideoCapture(path)
        self.video_path = os.path.abspath(path)
        self.fps, self.total_frames, self.width, self.height = info
        self.video_info_var.set(f"{Path(path).name} | {self.width}×{self.height} | {self.fps:.3f} 帧/秒 | "
                                f"{self.total_frames} 帧 | {seconds_to_text(self.total_frames / self.fps if self.fps else 0)}")

        # 清空上一视频状态
        self.annotations = {}
        self.phases = []
        self.events = []
        self.phase_scores = empty_phase_scores()
        self.manual_phase_scores = {}
        self.manual_total_score = None
        self.saved_payload = {}
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.clipboard_incision = None
        self.clipboard_info_var.set("剪贴板：空")
        self.dirty = False
        self.incision_items = []
        self.selected_incision_index = None
        self.loaded_frame_key = None
        self.drag_mode = None
        self.video_meta = {"video_name": Path(path).name, "video_width": self.width,
                           "video_height": self.height, "fps": self.fps, "total_frames": self.total_frames}

        target = json_path or self._find_annotation_file(path)
        if target:
            try:
                with open(target, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                self._ingest_payload(payload, target)
                self.file_info_var.set(f"标注：{target}（{self.source_format} 格式）")
                self.dirty = True   # 保存时统一按新格式写回
            except Exception as exc:
                messagebox.showwarning("读取提示", f"标注文件无法读取，将尝试 AI 预标注或新建标注。\n{exc}")
                target = None

        if not target:
            candidate = self._find_ai_prediction(path)
            preview = Path(path).with_suffix(".preview.jpg")
            if not preview.exists():
                try:
                    cap = cv2.VideoCapture(path)
                    ok, frame = cap.read()
                    cap.release()
                    if ok:
                        cv2.imencode(".jpg", frame)[1].tofile(str(preview))
                except Exception:
                    pass
            answer = False
            if candidate:
                answer = messagebox.askyesno(
                    "发现 AI 预标注",
                    f"视频同目录发现：\n{Path(candidate).name}\n\n是否以它为初始标注并开始人工校正？\n"
                    f"（选“否”则新建空白标注）")
            elif preview.exists():
                answer = messagebox.askyesno(
                    "导入 AI 预标注",
                    "没有找到与视频同名的标注文件。\n\n是否导入 AI 推理生成的标注 JSON？\n"
                    "导入后会保存为“标注/<视频名>_标注.json”，原 AI 文件保持不变。\n"
                    "（若该视频本已有标注文件，请选“否”以避免覆盖）")
            if answer:
                ai = candidate or filedialog.askopenfilename(
                    title="选择 AI 推理生成的标注 JSON",
                    initialdir=str(Path(path).parent),
                    filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")])
                if ai:
                    try:
                        with open(ai, "r", encoding="utf-8") as f:
                            payload = json.load(f)
                        self._ingest_payload(payload, ai)
                        self.file_info_var.set(f"标注：来源 {Path(ai).name}（保存到 {self._default_output_path(path)}）")
                        self.dirty = True
                    except Exception as exc:
                        messagebox.showwarning("读取提示", f"AI 标注读取失败，将新建空白标注。\n{exc}")

        self.output_path = json_path or self._find_annotation_file(path) or None
        source_file = target
        if not self.output_path:
            self.output_path = self._default_output_path(path)
        if not self.annotations:
            self.file_info_var.set(f"标注：{self.output_path}（新建）")
        elif source_file and Path(source_file).resolve() != Path(self.output_path).resolve():
            self.file_info_var.set(f"标注：读取 {Path(source_file).name} 共 {len(self.annotations)} 帧 · 保存到 {self.output_path}")
        else:
            self.file_info_var.set(f"标注：{self.output_path}（{len(self.annotations)} 帧）")

        start = min(self.annotations) if self.annotations else 0
        self.refresh_phase_tree()
        self.refresh_event_tree()
        self.refresh_summary()
        self.refresh_progress()
        self._apply_selected_phase_score()
        self._load_frame_without_commit(start)

        # 载入结果提示（与 V2.2 一致：自动加载已有标注时告知用户）
        if self.annotations:
            boxed = sum(1 for fr in self.annotations.values() if fr.get("incisions"))
            confirmed = sum(1 for fr in self.annotations.values()
                            if fr.get("incisions") and fr.get("annotation_quality", {}).get("is_valid"))
            lines = [
                "已成功加载标注数据：",
                Path(self.output_path).name,
                f"标注帧：{len(self.annotations)} 帧（其中带框 {boxed} 帧，已人工确认 {confirmed} 帧）",
                f"手术阶段：{len(self.phases)} 条　异常事件：{len(self.events)} 条",
                f"起始位置：第 {start} 帧",
            ]
            if source_file and Path(source_file).resolve() != Path(self.output_path).resolve():
                lines.insert(2, f"标注来源：{Path(source_file).name}")
                lines.append(f"保存到：{self.output_path}")
            messagebox.showinfo("加载标注成功", "\n".join(lines))
        else:
            self.status.config(text=f"未找到已有标注，已新建：{self.output_path}")
        return True

    def _annotation_dirs(self, video_path):
        base = Path(video_path).parent
        return [base / ANNOTATION_SUBDIR, base]

    def _find_annotation_file(self, video_path):
        stem = Path(video_path).stem
        names = [f"{stem}_标注.json", f"{stem}_annotations.json", f"{stem}.json"]
        for folder in self._annotation_dirs(video_path):
            for name in names:
                cand = folder / name
                if cand.is_file():
                    return str(cand)
        return None

    def _default_output_path(self, video_path):
        folder = self._annotation_dirs(video_path)[0]
        folder.mkdir(parents=True, exist_ok=True)
        return str(folder / f"{Path(video_path).stem}_标注.json")

    def _find_ai_prediction(self, video_path):
        stem = Path(video_path).stem
        pattern = re.compile(r"(pred|pre_?label|auto|_ai|yolo)", re.IGNORECASE)
        for folder in self._annotation_dirs(video_path):
            if not folder.is_dir():
                continue
            for cand in sorted(folder.glob("*.json")):
                if stem in cand.name and pattern.search(cand.name):
                    return str(cand)
        return None

    def _ingest_payload(self, payload, path=None):
        """解析新格式（frames 数组）或 V2.x 旧格式（frames 字典），并保留原始字段。"""
        self.saved_payload = copy.deepcopy(payload) if isinstance(payload, dict) else {}
        payload = payload if isinstance(payload, dict) else {}
        frames = payload.get("frames")
        self.annotations = {}
        if isinstance(frames, list):
            self.source_format = "array"
            for i, item in enumerate(frames):
                fr = self._normalize_frame(item, i)
                self.annotations[str(fr["frame_index"])] = fr
        elif isinstance(frames, dict):
            self.source_format = "dict"
            for key, item in frames.items():
                fr = self._normalize_frame(item, key)
                self.annotations[str(fr["frame_index"])] = fr
        self.phases = [p for p in payload.get("phases") or [] if isinstance(p, dict)]
        self.events = [e for e in payload.get("events") or [] if isinstance(e, dict)]
        scores = merge_phase_scores(payload.get("phase_scores"))
        if not any(v is not None for v in scores.values()):
            for p in self.phases:
                if p.get("score") is not None and p.get("name") in scores:
                    scores[p["name"]] = as_float(p.get("score"))
        self.phase_scores = scores
        self.manual_total_score = payload.get("total_score")
        info = payload.get("video_info") or payload.get("video") or {}
        for key in ("fps", "total_frames"):
            if not getattr(self, key) and info.get(key):
                setattr(self, key, as_float(info.get(key), 0))

    @staticmethod
    def _normalize_frame(raw, key=None):
        raw = raw if isinstance(raw, dict) else {}
        fid = raw.get("frame_index", raw.get("frame_id", key))
        fid = as_int(fid, 0)
        items = raw.get("incisions")
        if items is None:
            old = raw.get("incision")
            items = [old] if isinstance(old, dict) else []
        items = [normalize_incision(it, i) for i, it in enumerate(items, 1)]
        occ = raw.get("occlusion") or {}
        reasons = occ.get("reasons") if isinstance(occ, dict) else None
        if reasons is None and isinstance(occ, dict):
            reasons = [k for k, _ in OCCLUSION_KEYS if occ.get(k)]
        quality = raw.get("annotation_quality") if isinstance(raw.get("annotation_quality"), dict) else {}
        is_valid = quality.get("is_valid", quality.get("reviewed", False))
        ts = as_float(raw.get("timestamp_seconds"))
        return {
            "frame_index": fid,
            "timestamp_seconds": ts,
            "phase": raw.get("phase") or PHASES[0],
            "incisions": items,
            "occlusion": {"reasons": list(reasons or []),
                          "description": occ.get("description", "") if isinstance(occ, dict) else ""},
            "tissue": dict(raw.get("tissue") or {"area": None, "shape": None}),
            "annotation_quality": {"is_valid": bool(is_valid),
                                   "note": quality.get("note", quality.get("notes", "")) or ""},
        }

    def open_json(self):
        path = filedialog.askopenfilename(
            title="选择标注文件",
            filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc))
            return
        video = self._guess_video(payload, path)
        if video and (self.cap is None or os.path.abspath(video) != os.path.abspath(self.video_path or "")):
            self._load_video(video, json_path=path)
        else:
            self._ingest_payload(payload, path)
            self.output_path = os.path.abspath(path)
            self.dirty = True
            self.file_info_var.set(f"标注：{self.output_path}（{self.source_format} 格式）")
            self.refresh_phase_tree()
            self.refresh_event_tree()
            self.refresh_summary()
            self.refresh_progress()
            self._load_frame_without_commit(self.frame_id)

    def _guess_video(self, payload, json_path):
        candidates = []
        info = (payload.get("video_info") or payload.get("video") or {}) if isinstance(payload, dict) else {}
        for key in ("video_path", "video_name", "file_name"):
            value = info.get(key)
            if value:
                candidates.append(Path(str(value)))
        stem = Path(json_path).stem.replace("_标注", "").replace("_annotations", "")
        candidates.append(Path(json_path).with_name(stem + ".mp4"))
        for cand in candidates:
            if cand.is_file():
                return str(cand.resolve())
        for folder in self._annotation_dirs(json_path):
            for ext in VIDEO_EXTS:
                cand = folder / (stem + ext)
                if cand.is_file():
                    return str(cand)
        if self.cap is not None:
            return None
        chosen = filedialog.askopenfilename(
            title="选择该标注对应的视频（若标注来自其它视频，也可另建标注）",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.m4v"), ("所有文件", "*.*")])
        return chosen or None

    def reload_json(self):
        if not self.output_path or not Path(self.output_path).is_file():
            messagebox.showinfo("提示", "当前没有已保存的标注文件。")
            return
        if self.dirty and not messagebox.askyesno("确认", "当前有未保存的修改，重新加载将丢弃它们。继续吗？"):
            return
        try:
            with open(self.output_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc))
            return
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._ingest_payload(payload, self.output_path)
        self.dirty = False
        self.file_info_var.set(f"标注：{self.output_path}")
        self.refresh_phase_tree()
        self.refresh_event_tree()
        self.refresh_summary()
        self.refresh_progress()
        self._load_frame_without_commit(self.frame_id if str(self.frame_id) in self.annotations or self.cap else 0)

    def save_json(self):
        if self.cap is None:
            messagebox.showwarning("提示", "请先打开手术视频。")
            return
        self._commit_current_frame()
        if not self.output_path:
            self.output_path = filedialog.asksaveasfilename(
                defaultextension=".json", filetypes=[("JSON 文件", "*.json")])
            if not self.output_path:
                return
        payload = self._build_payload()
        try:
            Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.output_path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(temp_path, self.output_path)
            self.dirty = False
            self.file_info_var.set(f"标注：{self.output_path}")
            self.update_frame_summary()
            self.refresh_progress()
            self.status.config(
                text=f"保存成功：{self.output_path} | 标注 {len(self.annotations)} 帧 | "
                     f"阶段 {len(self.phases)} 条 | 异常事件 {len(self.events)} 条")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))

    def _build_payload(self):
        """输出新格式；保留原文件中未处理的字段与版本号。"""
        frames = []
        for fid in sorted(self.annotations):
            fr = self.annotations[fid]
            ts = fr.get("timestamp_seconds")
            if ts is None:
                ts = round(fid / self.fps, 3) if self.fps else None
            frames.append({
                "frame_index": fid,
                "timestamp_seconds": ts,
                "phase": fr.get("phase") or PHASES[0],
                "incisions": [refresh_center(copy.deepcopy(inc)) for inc in fr.get("incisions") or []],
            })
        total_score, _, _ = self.calculate_total_score()
        phases = [dict(p, score=self.phase_scores.get(p.get("name"), p.get("score")))
                  for p in self.phases]
        payload = {
            "schema_version": self.saved_payload.get("schema_version") or DEFAULT_SCHEMA_VERSION,
            "video_info": {
                "video_name": Path(self.video_path).name if self.video_path else None,
                "video_width": self.width, "video_height": self.height,
                "fps": self.fps, "total_frames": self.total_frames,
            },
            "frames": frames,
            "phases": phases,
            "events": self.events,
            "phase_scores": dict(self.phase_scores),
            "total_score": round(total_score, 4) if total_score is not None else self.manual_total_score,
        }
        for key, value in self.saved_payload.items():
            if key not in payload:
                payload[key] = value
        return payload

    def _close_cap(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def current_time(self):
        return self.frame_id / self.fps if self.fps > 0 else 0.0

    def set_time_from_current(self, variable):
        variable.set(seconds_to_text(self.current_time()))

    def step_frame(self, delta):
        if self.cap is None:
            return
        self.load_frame(self.frame_id + delta)

    def step_seconds(self, seconds):
        if self.cap is not None and self.fps > 0:
            self.load_frame(self.frame_id + round(seconds * self.fps))

    def goto_frame(self, frame_id):
        if self.cap is not None:
            self.load_frame(frame_id)

    def goto_entry(self):
        try:
            self.goto_frame(int(self.frame_entry_var.get()))
        except ValueError:
            messagebox.showwarning("输入错误", "帧号必须是整数。")

    def _next_annotated_frame(self, current):
        """AI 反打为稀疏帧时，前后逐帧会看到大量空帧，这里跳到下一个带框帧。"""
        if not self.sparse_nav_var.get():
            return None
        later = [int(f) for f in self.box_frame_keys() if int(f) > current]
        return min(later) if later else None

    def _prev_annotated_frame(self, current):
        if not self.sparse_nav_var.get():
            return None
        earlier = [int(f) for f in self.box_frame_keys() if int(f) < current]
        return max(earlier) if earlier else None

    def box_frame_keys(self):
        """带框帧的键（字符串），按帧号排序。"""
        return sorted((k for k, fr in self.annotations.items() if fr.get("incisions")), key=int)

    # ========================== 帧加载 ==========================
    def load_frame(self, frame_id):
        if self.cap is None:
            return
        self._commit_current_frame()
        frame_id = max(0, min(int(frame_id), max(0, self.total_frames - 1)))
        self.frame_id = frame_id
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame = self.cap.read()
        if not ok:
            self.status.config(text=f"无法读取第 {frame_id} 帧")
            return
        self.current_bgr = frame
        self._load_annotation_into_controls()
        self.render()
        self.frame_info.config(text=f"帧号 {frame_id}/{max(0, self.total_frames - 1)} | {seconds_to_text(self.current_time())}")
        self.frame_entry_var.set(str(frame_id))
        self.update_frame_summary()

    def _current_record(self):
        return self.annotations.get(str(self.frame_id))

    def _load_frame_without_commit(self, frame_id=None):
        """标注数据被替换（打开新 JSON / 重新加载 / 推理合并）后刷新画面。

        此时界面上的框属于旧数据，绝不能回写到新标注里，因此加载期间禁止提交。
        """
        if self.cap is None:
            return
        if frame_id is None:
            frame_id = self.frame_id
        self._suppress_commit = True
        try:
            self.load_frame(frame_id)
        finally:
            self._suppress_commit = False

    def _phase_at(self, frame_id):
        t = frame_id / self.fps if self.fps > 0 else 0.0
        best = None
        for p in sorted(self.phases, key=lambda x: as_float(x.get("start_seconds"), 0) or 0):
            s = as_float(p.get("start_seconds"))
            e = as_float(p.get("end_seconds"))
            if s is None:
                continue
            if s <= t and (e is None or t <= e + 1e-6):
                return p.get("name") or PHASES[0]
            if s <= t:
                best = p.get("name") or best
        return best or PHASES[0]

    def _load_annotation_into_controls(self):
        self.loading_controls = True
        record = self._current_record()
        items = record.get("incisions") if record else []
        self.incision_items = [normalize_incision(it, i) for i, it in enumerate(items or [], 1)]
        record_valid = bool(record and record.get("annotation_quality", {}).get("is_valid"))
        if not self.incision_items and record_valid:
            self.incision_items = [new_incision(index=1, visibility_state="完全不可见")]
        self.selected_incision_index = 0 if self.incision_items else None
        self._sync_incision_list()
        self._load_selected_incision_controls()
        if record:
            self.phase_var.set(record.get("phase") or PHASES[0])
            reasons = set(record.get("occlusion", {}).get("reasons") or [])
            for key, _ in OCCLUSION_KEYS:
                self.occlusion_vars[key].set(key in reasons)
            self.mark_valid_var.set(record_valid)
            self.note_var.set(record.get("annotation_quality", {}).get("note", ""))
        else:
            self.phase_var.set(self._phase_at(self.frame_id))
            for var in self.occlusion_vars.values():
                var.set(False)
            self.mark_valid_var.set(False)
            self.note_var.set("")
        if hasattr(self, "phase_tree") and not self.phase_tree.selection() and hasattr(self, "phase_name_var"):
            self.phase_name_var.set(self.phase_var.get() or PHASES[0])
        self.loaded_frame_key = str(self.frame_id)
        self.loading_controls = False

    @property
    def selected_incision(self):
        if self.selected_incision_index is None:
            return None
        if 0 <= self.selected_incision_index < len(self.incision_items):
            return self.incision_items[self.selected_incision_index]
        return None

    @property
    def center(self):
        inc = self.selected_incision
        return inc.get("center") if inc else None

    @property
    def bbox(self):
        inc = self.selected_incision
        return inc.get("bbox") if inc else None

    def _load_selected_incision_controls(self):
        inc = self.selected_incision
        if inc is None:
            self.visibility_var.set("清晰可见")
            self.source_var.set("直接观察")
            self.confidence_var.set("")
            return
        self.visibility_var.set(inc.get("visibility_state", "清晰可见"))
        self.source_var.set(inc.get("location_source", "直接观察"))
        conf = inc.get("annotator_confidence")
        self.confidence_var.set("" if conf is None else str(conf))

    def _apply_selected_incision_controls(self):
        inc = self.selected_incision
        if inc is None:
            return
        inc["visibility_state"] = self.visibility_var.get()
        inc["location_source"] = self.source_var.get()
        text = self.confidence_var.get().strip()
        try:
            value = float(text) if text else None
            if value is not None and not 0 <= value <= 1:
                value = None
        except ValueError:
            value = None
        inc["annotator_confidence"] = value

    def _sync_incision_list(self):
        if not hasattr(self, "incision_listbox"):
            return
        self.incision_listbox.delete(0, tk.END)
        for i, inc in enumerate(self.incision_items):
            self.incision_listbox.insert(tk.END, self._incision_label(inc, i))
            if inc.get("bbox") is None:
                self.incision_listbox.itemconfig(i, foreground="#D02020")
            elif self._is_low_conf(inc):
                self.incision_listbox.itemconfig(i, foreground="#C06000")
            elif inc.get("visibility_state", "清晰可见") != "清晰可见":
                self.incision_listbox.itemconfig(i, foreground="#666666")
            elif self._same_as_next_frame(inc):
                self.incision_listbox.itemconfig(i, foreground="#0050A0")
        if self.selected_incision_index is not None and self.incision_items:
            idx = max(0, min(self.selected_incision_index, len(self.incision_items) - 1))
            self.incision_listbox.selection_clear(0, tk.END)
            self.incision_listbox.selection_set(idx)
            self.incision_listbox.activate(idx)
            self.incision_listbox.see(idx)

    @staticmethod
    def _is_low_conf(inc):
        mc = as_float(inc.get("model_confidence"))
        return mc is not None and mc < LOW_CONFIDENCE

    def _same_as_next_frame(self, inc):
        """当前框与其后标注帧中的同名框位置完全一致（常见于 AI 稀疏帧复制）。"""
        nxt = self._next_annotated_frame(self.frame_id)
        if nxt is None:
            return False
        for other in self.annotations[str(nxt)].get("incisions") or []:
            if other.get("id") == inc.get("id") and normalize_box(other.get("bbox")) == normalize_box(inc.get("bbox")):
                return True
        return False

    @staticmethod
    def _incision_label(inc, index):
        box = inc.get("bbox")
        center = inc.get("center")
        parts = [inc.get("id") or f"切口_{index + 1:03d}"]
        parts.append("矩形 " + (",".join(f"{v:.0f}" for v in box) if box else "未绘制"))
        parts.append("中心 " + (f"{center[0]:.1f},{center[1]:.1f}" if center else "-"))
        note = []
        if inc.get("visibility_state") and inc.get("visibility_state") != "清晰可见":
            note.append(inc["visibility_state"])
        mc = as_float(inc.get("model_confidence"))
        if mc is not None:
            note.append(f"置信度{mc:.2f}")
        if inc.get("annotation_source") and "人工" not in str(inc.get("annotation_source")):
            note.append(str(inc.get("annotation_source")))
        return " | ".join(parts) + (f" [{'; '.join(note)}]" if note else "")

    # ========================== 帧回写 ==========================
    def _commit_current_frame(self):
        """把当前界面状态写回内存（无变化时不做任何事）。"""
        if self._suppress_commit:
            return
        if self.cap is None or self.current_bgr is None:
            return
        self._apply_selected_incision_controls()
        key = str(self.frame_id)
        existing = self.annotations.get(key)
        items = [refresh_center(copy.deepcopy(inc)) for inc in self.incision_items]
        reasons = [k for k, _ in OCCLUSION_KEYS if self.occlusion_vars[k].get()]
        is_valid = bool(self.mark_valid_var.get())
        phase = self.phase_var.get()
        if existing is None:
            changed = bool(items) or is_valid or bool(self.note_var.get().strip()) or bool(reasons)
            if not changed:
                return
            self.annotations[key] = self._normalize_frame({
                "frame_index": self.frame_id,
                "timestamp_seconds": round(self.current_time(), 3) if self.fps else None,
                "phase": phase,
                "incisions": items,
                "occlusion": {"reasons": reasons},
                "annotation_quality": {"is_valid": is_valid, "note": self.note_var.get()},
            })
            return
        new_quality = dict(existing.get("annotation_quality") or {}, is_valid=is_valid, note=self.note_var.get())
        new_occlusion = dict(existing.get("occlusion") or {}, reasons=reasons)
        if (existing.get("incisions") == items and existing.get("phase") == phase
                and existing.get("annotation_quality") == new_quality
                and existing.get("occlusion") == new_occlusion):
            return
        existing.update({"incisions": items, "phase": phase,
                         "annotation_quality": new_quality, "occlusion": new_occlusion})
        if self.fps:
            existing["timestamp_seconds"] = round(self.current_time(), 3)

    # ========================== 撤销/记录 ==========================
    def _snapshot(self, frame_id=None):
        fid = self.frame_id if frame_id is None else frame_id
        rec = self.annotations.get(str(fid))
        return {"frame": fid, "record": copy.deepcopy(rec), "incisions": copy.deepcopy(self.incision_items),
                "current": fid == self.frame_id}

    def _push_undo(self, snapshot=None):
        self.undo_stack.append(snapshot or self._snapshot())
        if len(self.undo_stack) > 300:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def mark_dirty(self, record_history=True):
        if self.loading_controls:
            return
        if record_history:
            self._push_undo()
        self.dirty = True
        self.render()
        self.update_frame_summary()

    def undo(self):
        if not self.undo_stack:
            self.status.config(text="没有可撤销的操作。")
            return
        snap = self.undo_stack.pop()
        current = self._snapshot(snap["frame"]) if snap["frame"] != self.frame_id else {
            "frame": self.frame_id, "record": copy.deepcopy(self._current_record()),
            "incisions": copy.deepcopy(self.incision_items), "current": True}
        self.redo_stack.append(current)
        self._restore_snapshot(snap)
        self.dirty = True

    def redo(self):
        if not self.redo_stack:
            self.status.config(text="没有可重做的操作。")
            return
        snap = self.redo_stack.pop()
        current = self._snapshot(snap["frame"]) if snap["frame"] != self.frame_id else {
            "frame": self.frame_id, "record": copy.deepcopy(self._current_record()),
            "incisions": copy.deepcopy(self.incision_items), "current": True}
        self.undo_stack.append(current)
        self._restore_snapshot(snap)
        self.dirty = True

    def _restore_snapshot(self, snap):
        fid = snap["frame"]
        rec = snap.get("record")
        if rec is None:
            self.annotations.pop(str(fid), None)
        else:
            self.annotations[str(fid)] = copy.deepcopy(rec)
        if fid == self.frame_id:
            if snap.get("current"):
                self.incision_items = copy.deepcopy(snap.get("incisions") or [])
                if self.selected_incision_index is not None:
                    self.selected_incision_index = min(self.selected_incision_index,
                                                       max(0, len(self.incision_items) - 1))
                if not self.incision_items:
                    self.selected_incision_index = None
                self._sync_incision_list()
                self._load_selected_incision_controls()
                self.render()
            else:
                self._load_annotation_into_controls()
                self.render()
        else:
            self.load_frame(fid)
        self.refresh_progress()
        self.update_frame_summary()
        self.status.config(text=f"已恢复帧 {fid} 的标注。")

    # ========================== 鼠标交互 ==========================
    def canvas_to_image(self, x, y):
        if self.scale <= 0:
            return [0, 0]
        return [max(0, min(self.width - 1, int(round((x - self.offset_x) / self.scale)))),
                max(0, min(self.height - 1, int(round((y - self.offset_y) / self.scale))))]

    def image_to_canvas(self, x, y):
        return self.offset_x + x * self.scale, self.offset_y + y * self.scale

    def _handle_radius(self):
        return max(4.0, 8.0 / max(self.scale, 1e-6))

    def _handles(self, box):
        x1, y1, x2, y2 = box
        xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
        return {"nw": (x1, y1), "n": (xm, y1), "ne": (x2, y1), "e": (x2, ym),
                "se": (x2, y2), "s": (xm, y2), "sw": (x1, y2), "w": (x1, ym)}

    def hit_test(self, point):
        """返回 (框索引, 'handle'|'move'|None) 与把手名称。"""
        r = self._handle_radius()
        order = []
        if self.selected_incision_index is not None:
            order.append(self.selected_incision_index)
        order += [i for i in range(len(self.incision_items)) if i != self.selected_incision_index]
        for idx in order:
            box = normalize_box(self.incision_items[idx].get("bbox"))
            if not box:
                continue
            for name, (hx, hy) in self._handles(box).items():
                if abs(point[0] - hx) <= r and abs(point[1] - hy) <= r:
                    return idx, "handle", name
        for idx in order:
            box = normalize_box(self.incision_items[idx].get("bbox"))
            if box and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]:
                return idx, "move", None
        return None, None, None

    def on_mouse_down(self, event):
        if self.current_bgr is None:
            return
        point = self.canvas_to_image(event.x, event.y)
        point = [min(max(p, 0), lim - 1) for p, lim in zip(point, (self.width, self.height))]
        idx, kind, name = self.hit_test(point)
        self.drag_moved = False
        if kind is None:
            self._push_undo()
            self.incision_items.append(new_incision(index=len(self.incision_items) + 1,
                                                    visibility_state=self.visibility_var.get(),
                                                    location_source=self.source_var.get()))
            self.selected_incision_index = len(self.incision_items) - 1
            self.drag_mode = "new"
            self.drag_start = point
            self.drag_orig_box = None
            self._sync_incision_list()
            self.render()
            return
        if idx != self.selected_incision_index:
            self.selected_incision_index = idx
            self._sync_incision_list()
            self._load_selected_incision_controls()
        self._push_undo()
        self.drag_mode = "resize" if kind == "handle" else "move"
        self.resize_handle = name
        self.drag_start = point
        self.drag_orig_box = list(normalize_box(self.incision_items[idx].get("bbox")))
        self.render()

    def _box_from_drag(self, point):
        box = list(self.drag_orig_box)
        if self.drag_mode == "move":
            dx, dy = point[0] - self.drag_start[0], point[1] - self.drag_start[1]
            return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]
        h = self.resize_handle or ""
        if "w" in h:
            box[0] = min(point[0], box[2] - 1)
        if "e" in h:
            box[2] = max(point[0], box[0] + 1)
        if "n" in h:
            box[1] = min(point[1], box[3] - 1)
        if "s" in h:
            box[3] = max(point[1], box[1] + 1)
        return box

    def on_mouse_move(self, event):
        if self.current_bgr is None:
            return
        point = self.canvas_to_image(event.x, event.y)
        if self.drag_mode is None:
            self.on_canvas_motion(event)
            return
        self.drag_moved = True
        self.dirty = True
        if self.drag_mode == "new":
            inc = self.selected_incision
            if inc is not None:
                inc["bbox"] = normalize_box([self.drag_start[0], self.drag_start[1], point[0], point[1]])
                refresh_center(inc)
        else:
            inc = self.selected_incision
            if inc is not None:
                inc["bbox"] = normalize_box(self._box_from_drag(point))
                refresh_center(inc)
        self.render()
        self._update_overlay()

    def on_mouse_up(self, event):
        if self.drag_mode is None:
            return
        mode = self.drag_mode
        self.drag_mode = None
        self.resize_handle = None
        if mode == "new":
            inc = self.selected_incision
            if inc is not None:
                if not self.drag_moved or inc.get("bbox") is None:
                    self.incision_items.pop(self.selected_incision_index)
                    self.selected_incision_index = 0 if self.incision_items else None
                    if not self.drag_moved:
                        self.undo_stack.pop() if self.undo_stack else None
                    self._sync_incision_list()
                    self.render()
                    self.update_frame_summary()
                    return
                inc["visibility_state"] = self.visibility_var.get()
        self._sync_incision_list()
        self._apply_selected_incision_controls()
        self.loading_controls = False
        self._commit_current_frame()
        self.dirty = True
        self.render()
        self.update_frame_summary()
        self.refresh_progress()

    def on_canvas_motion(self, event):
        if self.current_bgr is None:
            return
        point = self.canvas_to_image(event.x, event.y)
        idx, kind, name = self.hit_test(point)
        self.canvas.config(cursor=HANDLE_CURSORS.get(name, "fleur" if kind == "move" else "crosshair"))
        self._update_overlay(point if self.drag_mode is None else None)

    def _update_overlay(self, point=None):
        """在底部状态栏显示光标处的图像坐标与框信息。"""
        if point is None:
            return
        x, y = point[0], point[1]
        parts = [f"坐标 x={x}  y={y}"]
        for inc in self.incision_items:
            box = normalize_box(inc.get("bbox"))
            center = inc.get("center")
            if box and box[0] <= x <= box[2] and box[1] <= y <= box[3] and center:
                parts.append(f"{inc.get('id')}  中心=({center[0]:.1f}, {center[1]:.1f})  "
                             f"宽={box[2] - box[0]:.0f} 高={box[3] - box[1]:.0f}")
                break
        self.status.config(text="    ".join(parts))

    def on_right_click(self, event):
        if self.current_bgr is None:
            return
        point = self.canvas_to_image(event.x, event.y)
        idx, kind, _name = self.hit_test(point)
        if idx is not None:
            self.selected_incision_index = idx
            self._sync_incision_list()
            self._load_selected_incision_controls()
            self.render()
        menu = tk.Menu(self, tearoff=0)
        if idx is not None:
            menu.add_command(label="复制此框（Ctrl+C）", command=self.copy_selected_incision)
            menu.add_command(label="粘贴到当前帧（Ctrl+V）", command=self.paste_incision)
            menu.add_separator()
            menu.add_command(label="删除此框（Backspace）", command=self.delete_incision)
            menu.add_command(label="删除前一帧的框", command=self.delete_prev_frame_box)
            menu.add_command(label="删除后一帧的框", command=self.delete_next_frame_box)
            menu.add_command(label="复制此框到下一帧", command=self.copy_to_next_frame)
            menu.add_separator()
        else:
            menu.add_command(label="粘贴到当前帧（Ctrl+V）", command=self.paste_incision)
            menu.add_separator()
        menu.add_command(label="在此新建矩形框（60×60）", command=lambda: self.add_box_at(point))
        menu.add_command(label="把当前框居中", command=self.center_current_box)
        menu.add_separator()
        menu.add_command(label="撤销", command=self.undo)
        menu.add_command(label="重做", command=self.redo)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def on_incision_select(self, _event=None):
        if not self.incision_items or self.loading_controls:
            return
        selection = self.incision_listbox.curselection()
        if not selection:
            return
        idx = int(selection[0])
        if idx == self.selected_incision_index:
            return
        self._apply_selected_incision_controls()
        self.selected_incision_index = idx
        self._load_selected_incision_controls()
        self.render()
        self.update_frame_summary()

    def on_incision_double_click(self, _event=None):
        inc = self.selected_incision
        if inc is None:
            return
        box = inc.get("bbox")
        center = inc.get("center")
        self.status.config(text=f"{inc.get('id')} | 矩形：{box} | 中心：{center} | "
                                f"来源：{inc.get('annotation_source')} | 置信度：{inc.get('model_confidence')}")

    def on_canvas_resize(self, event):
        self.canvas_w, self.canvas_h = max(1, event.width), max(1, event.height)
        self.render()

    # ============================ 渲染 ============================
    def render(self):
        if self.current_bgr is None:
            return
        self.canvas.delete("all")
        rgb = cv2.cvtColor(self.current_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.scale = min(self.canvas_w / w, self.canvas_h / h) if w and h else 1.0
        disp_w, disp_h = max(1, int(w * self.scale)), max(1, int(h * self.scale))
        self.offset_x, self.offset_y = (self.canvas_w - disp_w) / 2, (self.canvas_h - disp_h) / 2
        image = Image.fromarray(rgb).resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(image)
        self.canvas.create_image(self.offset_x, self.offset_y, anchor="nw", image=self.tk_image)

        for i, inc in enumerate(self.incision_items):
            box = normalize_box(inc.get("bbox"))
            if not box:
                continue
            selected = (i == self.selected_incision_index)
            low = self._is_low_conf(inc)
            not_clear = inc.get("visibility_state", "清晰可见") != "清晰可见"
            if low and self.show_low_conf_var.get():
                color, dash = "#FFA000", (5, 3)
            elif not_clear and self.show_other_var.get():
                color, dash = "#9A9A9A", (6, 3)
            elif self._same_as_next_frame(inc):
                color, dash = "#33A0FF", (6, 3)
            else:
                color, dash = "#22DD22", None
            if self.show_bbox_var.get() or selected:
                x1, y1 = self.image_to_canvas(box[0], box[1])
                x2, y2 = self.image_to_canvas(box[2], box[3])
                self.canvas.create_rectangle(x1, y1, x2, y2, outline=color,
                                             width=3 if selected else 2, dash=dash)
                label = inc.get("id", f"切口_{i + 1:03d}")
                mc = as_float(inc.get("model_confidence"))
                if mc is not None:
                    label += f"  {mc:.2f}"
                self.canvas.create_text(x1 + 3, max(2, y1 - 3), text=label, fill="#FFFFFF",
                                        anchor="sw", font=("Arial", 9, "bold"))
            if selected:
                for hx, hy in self._handles(box).values():
                    cx, cy = self.image_to_canvas(hx, hy)
                    self.canvas.create_rectangle(cx - 3, cy - 3, cx + 3, cy + 3,
                                                 outline="#FFCC00", width=2)
            self._draw_center(inc, selected)
        if self.drag_mode == "new":
            inc = self.selected_incision
            if inc is not None and inc.get("bbox"):
                box = inc["bbox"]
                x1, y1 = self.image_to_canvas(box[0], box[1])
                x2, y2 = self.image_to_canvas(box[2], box[3])
                self.canvas.create_rectangle(x1, y1, x2, y2, outline="#FFCC00", width=2, dash=(4, 2))

    def _draw_center(self, inc, selected=False):
        center = inc.get("center")
        box = normalize_box(inc.get("bbox"))
        if center is None and box:
            center = box_center(box)
        if center is None:
            return
        color = "#FF3B30" if selected else "#FF8080"
        if self.show_center_var.get():
            x, y = self.image_to_canvas(center[0], center[1])
            for a, b in (((x - 5, y), (x + 5, y)), ((x, y - 5), (x, y + 5))):
                self.canvas.create_line(a[0], a[1], b[0], b[1], fill=color, width=2)
            self.canvas.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill=color, outline="")
        if self.show_center_text_var.get():
            cx, cy = self.image_to_canvas(center[0], center[1])
            text = f"({center[0]:.1f}, {center[1]:.1f})"
            tx, ty = cx + 7, cy - 7
            tid = self.canvas.create_text(tx, ty, text=text, fill="#FFFF66", anchor="sw",
                                          font=("Arial", 9, "bold"))
            bbox = self.canvas.bbox(tid)
            if bbox:
                rect = self.canvas.create_rectangle(bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                                                    fill="#000000", outline="")
                self.canvas.tag_lower(rect, tid)

    # ========================== 编辑操作 ==========================
    def _new_box(self, center, size=None):
        size = size or max(40, int(min(self.width, self.height) * 0.08))
        cx, cy = center
        return new_incision(box=[cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2],
                            index=len(self.incision_items) + 1,
                            visibility_state=self.visibility_var.get(),
                            location_source=self.source_var.get())

    def add_box_at_center(self):
        self.add_box_at((self.width // 2, self.height // 2))

    def add_box_at(self, point):
        if self.current_bgr is None:
            return
        self._push_undo()
        self.incision_items.append(self._new_box(point))
        self.selected_incision_index = len(self.incision_items) - 1
        self._apply_selected_incision_controls()
        self.loading_controls = False
        self._commit_current_frame()
        self.dirty = True
        self._sync_incision_list()
        self.render()
        self.update_frame_summary()

    def center_current_box(self):
        inc = self.selected_incision
        box = normalize_box(inc.get("bbox")) if inc else None
        if not box:
            return
        bw, bh = box[2] - box[0], box[3] - box[1]
        cx, cy = self.width / 2, self.height / 2
        self._push_undo()
        inc["bbox"] = normalize_box([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        refresh_center(inc)
        self._commit_current_frame()
        self.dirty = True
        self._sync_incision_list()
        self.render()
        self.update_frame_summary()

    def _remove_current_box(self):
        if self.selected_incision is None:
            return False
        self.incision_items.pop(self.selected_incision_index)
        if self.incision_items:
            self.selected_incision_index = min(self.selected_incision_index, len(self.incision_items) - 1)
        else:
            self.selected_incision_index = None
        self._sync_incision_list()
        self._load_selected_incision_controls()
        return True

    def delete_incision(self):
        if self.selected_incision is None:
            # messagebox.showinfo("提示", "当前没有选中的框。")
            return
        self._push_undo()
        self._remove_current_box()
        self._commit_current_frame()
        self.dirty = True
        self.render()
        self.update_frame_summary()
        self.refresh_progress()

    def clear_frame_boxes(self):
        if not self.incision_items:
            return
        if not messagebox.askyesno("确认", "删除当前帧所有框？"):
            return
        self._push_undo()
        self.incision_items = []
        self.selected_incision_index = None
        self._sync_incision_list()
        self._commit_current_frame()
        self.dirty = True
        self.render()
        self.update_frame_summary()
        self.refresh_progress()

    def _neighbor_with_boxes(self, direction):
        fid = self.frame_id + direction
        while 0 <= fid <= max(0, self.total_frames - 1):
            rec = self.annotations.get(str(fid))
            if rec and rec.get("incisions"):
                return fid
            if abs(fid - self.frame_id) > (30 if direction < 0 else 300):
                break
            fid += direction
        return None

    def _delete_box_on_neighbor(self, direction):
        target = self._neighbor_with_boxes(direction)
        if target is None:
            self.status.config(text="该方向没有带框的标注帧。")
            return
        rec = self.annotations[str(target)]
        items = rec.get("incisions") or []
        same_index = self.selected_incision_index if self.selected_incision_index is not None else 0
        if len(items) == 1:
            self._push_undo(self._snapshot(target))
            self.annotations.pop(str(target))
            message = f"已删除帧 {target} 的唯一框（该帧标记被移除）。"
        else:
            idx = min(same_index, len(items) - 1)
            self._push_undo(self._snapshot(target))
            items.pop(idx)
            message = f"已删除帧 {target} 的 {idx + 1} 号框（剩余 {len(items)} 个）。"
        self.dirty = True
        self.refresh_progress()
        if target == self.frame_id:
            self._load_annotation_into_controls()
            self.render()
            self.update_frame_summary()
        self.status.config(text=message)

    def delete_prev_frame_box(self):
        self._delete_box_on_neighbor(-1)

    def delete_next_frame_box(self):
        self._delete_box_on_neighbor(1)

    def copy_to_next_frame(self):
        self._copy_to(self.frame_id + 1)

    def copy_to_next_annotated_frame(self):
        target = self._next_annotated_frame(self.frame_id)
        if target is None:
            messagebox.showinfo("提示", "之后没有其它带框的标注帧。")
            return
        self._copy_to(target)

    def _copy_to(self, target):
        self._paste_into(target, overwrite=False)

    # --------- Ctrl+C / Ctrl+V：跨帧复制选中的切口 ---------
    def copy_selected_incision(self, event=None):
        """复制当前选中的切口（每次按键都会用最新位置刷新剪贴板）。"""
        if self._focus_in_entry():
            return None
        inc = self.selected_incision
        if inc is None:
            self.status.config(text="没有选中的切口可复制。")
            return "break"
        self._apply_selected_incision_controls()
        self.clipboard_incision = copy.deepcopy({k: v for k, v in inc.items() if not k.startswith("_")})
        self.clipboard_incision["id"] = inc.get("id") or "切口"
        self.clipboard_info_var.set(f"已复制 {self.clipboard_incision['id']}（来自帧 {self.frame_id}），"
                                    f"到目标帧按 Ctrl+V 粘贴")
        self.status.config(text=f"已复制 {self.clipboard_incision['id']}（帧 {self.frame_id}），"
                                f"到目标帧按 Ctrl+V 粘贴。")
        return "break"

    def paste_incision(self, event=None):
        """把剪贴板中的切口粘贴到当前帧（追加，不覆盖已有框）。"""
        if self._focus_in_entry():
            return None
        self._paste_into(self.frame_id, overwrite=False, from_clipboard=True)
        return "break"

    def _paste_into(self, target, overwrite=False, from_clipboard=False):
        if target > max(0, self.total_frames - 1):
            messagebox.showinfo("提示", "已到视频最后一帧。")
            return False
        if from_clipboard:
            template = getattr(self, "clipboard_incision", None)
            if template is None:
                messagebox.showinfo("提示", "剪贴板里还没有切口，请先选中切口并按 Ctrl+C。")
                return False
            sources = [template]
        else:
            if not self.incision_items:
                messagebox.showinfo("提示", "当前帧没有可复制的框。")
                return False
            sources = [dict(inc) for inc in self.incision_items]
        same_frame = target == self.frame_id
        if not same_frame:
            self._commit_current_frame()
        rec = self.annotations.get(str(target))
        existing = list(rec.get("incisions") or []) if rec else []
        if existing and overwrite and not messagebox.askyesno(
                "确认", f"帧 {target} 已有 {len(existing)} 个框，是否用当前帧的框覆盖？"):
            return False
        if same_frame and self.current_bgr is None:
            messagebox.showinfo("提示", "尚未打开视频，无法粘贴到当前帧。")
            return False
        self._push_undo(self._snapshot(target))
        used_ids = {it.get("id") for it in existing}
        pasted = []
        for src in sources:
            new = new_incision(box=src.get("bbox"),
                               **{k: v for k, v in src.items() if k in COPYABLE_FIELDS and k != "id"})
            base_id = str(src.get("id") or "切口")
            new["id"] = self._unique_incision_id(used_ids, base_id)
            used_ids.add(new["id"])
            new["contour"] = src.get("contour")
            if new.get("annotation_source") and "AI" in str(new.get("annotation_source")):
                new["annotation_source"] = f"{new['annotation_source']}→人工校正"
            else:
                new["annotation_source"] = "人工标注（复制）"
            new["visibility_state"] = src.get("visibility_state", "清晰可见")
            new["location_source"] = src.get("location_source", "直接观察")
            refresh_center(new)
            pasted.append(new)
        items = pasted if overwrite else existing + pasted
        if same_frame:
            self.incision_items.extend(pasted)
            self.selected_incision_index = len(self.incision_items) - 1
            self._sync_incision_list()
            self._load_selected_incision_controls()
            self.render()
            self.loading_controls = False
            self._commit_current_frame()
        else:
            if not isinstance(rec, dict):
                # 目标帧为空：阶段名按时间线取，避免把源帧（AI）阶段串到别的阶段
                rec = {
                    "frame_index": target,
                    "timestamp_seconds": round(target / self.fps, 3) if self.fps else None,
                    "phase": self._phase_at(target),
                    "incisions": [],
                    "occlusion": {"reasons": [], "description": ""},
                    "tissue": {"area": None, "shape": None},
                    "annotation_quality": {"is_valid": False, "note": ""},
                }
            elif rec.get("timestamp_seconds") is None:
                rec["timestamp_seconds"] = round(target / self.fps, 3) if self.fps else None
            if not rec.get("phase"):
                rec["phase"] = self._phase_at(target)
            rec.setdefault("occlusion", {"reasons": [], "description": ""})
            rec.setdefault("tissue", {"area": None, "shape": None})
            rec.setdefault("annotation_quality", {"is_valid": False, "note": ""})
            rec["incisions"] = items
            self.annotations[str(target)] = rec
            self.annotations[str(target)] = rec
            self.load_frame(target)
            self._load_annotation_into_controls()
            self.render()
        self.dirty = True
        self.update_frame_summary()
        self.refresh_progress()
        self.status.config(text=f"已粘贴 {len(pasted)} 个框到帧 {target}（新增编号 "
                                f"{', '.join(x['id'] for x in pasted)}）。")
        return True

    @staticmethod
    def _unique_incision_id(used, base):
        """粘贴时若编号重复则加后缀，避免同一帧出现两个相同 id。"""
        if base not in used:
            return base
        n = 2
        while f"{base}_{n:02d}" in used:
            n += 1
        return f"{base}_{n:02d}"

    def clear_incision_clipboard(self):
        self.clipboard_incision = None
        self.clipboard_info_var.set("剪贴板：空")
        self.status.config(text="已清空切口剪贴板。")

    def _focus_in_entry(self):
        """光标在输入框时让 Ctrl+C / Ctrl+V 保持文本复制粘贴功能。"""
        widget = self.root.focus_get()
        return self._is_text_input(widget)

    def _copy_to(self, target):
        if target > max(0, self.total_frames - 1):
            messagebox.showinfo("提示", "已到视频最后一帧。")
            return
        if not self.incision_items:
            messagebox.showinfo("提示", "当前帧没有可复制的框。")
            return
        self._commit_current_frame()
        rec = self.annotations.get(str(target))
        if rec and rec.get("incisions") and not messagebox.askyesno(
                "确认", f"帧 {target} 已有框，是否用当前帧的框覆盖？"):
            return
        self._push_undo(self._snapshot(target))
        copied = [new_incision(box=inc.get("bbox"), **{k: v for k, v in inc.items()
                                                      if k in COPYABLE_FIELDS and k != "id"})
                  for inc in self.incision_items]
        for old, new in zip(self.incision_items, copied):
            new["id"] = old.get("id")
            new["contour"] = old.get("contour")
            if new.get("annotation_source") and "AI" in str(new.get("annotation_source")):
                new["annotation_source"] = f"{new['annotation_source']}→人工校正"
            else:
                new["annotation_source"] = "人工标注（复制）"
            refresh_center(new)
        base = rec or {}
        ts = base.get("timestamp_seconds")
        if ts is None:
            ts = round(target / self.fps, 3) if self.fps else None
        self.annotations[str(target)] = {
            "frame_index": target,
            "timestamp_seconds": ts,
            "phase": base.get("phase") or self.phase_var.get(),
            "incisions": copied,
            "occlusion": dict(base.get("occlusion") or {"reasons": [], "description": ""}),
            "tissue": dict(base.get("tissue") or {"area": None, "shape": None}),
            "annotation_quality": dict(base.get("annotation_quality") or {"is_valid": False, "note": ""}),
        }
        self.load_frame(target)
        self.dirty = True
        self.refresh_progress()
        self.status.config(text=f"已复制到帧 {target}。")

    def restore_prev_frame_from_earlier(self):
        """把上一标注帧的框恢复成更早那个标注帧的框（快速回退一次人工调整）。"""
        prev = self._neighbor_with_boxes(-1)
        if prev is None:
            messagebox.showinfo("提示", "前面没有带框的标注帧。")
            return
        earlier = None
        fid = prev - 1
        while fid >= 0:
            rec = self.annotations.get(str(fid))
            if rec and rec.get("incisions"):
                earlier = fid
                break
            fid -= 1
        if earlier is None:
            messagebox.showinfo("提示", "更早的帧里没有带框标注，无法恢复。")
            return
        if not messagebox.askyesno("确认", f"把帧 {prev} 的框恢复为帧 {earlier} 的框？"):
            return
        self._push_undo(self._snapshot(prev))
        src = self.annotations[str(earlier)]
        dst = self.annotations.get(str(prev)) or {"frame_index": prev}
        dst["incisions"] = [refresh_center(copy.deepcopy(inc)) for inc in src.get("incisions") or []]
        ts = dst.get("timestamp_seconds")
        if ts is None:
            ts = round(prev / self.fps, 3) if self.fps else None
        dst.setdefault("timestamp_seconds", ts)
        dst.setdefault("phase", src.get("phase") or self.phase_var.get())
        dst.setdefault("occlusion", {"reasons": [], "description": ""})
        dst.setdefault("tissue", {"area": None, "shape": None})
        dst.setdefault("annotation_quality", {"is_valid": False, "note": ""})
        self.annotations[str(prev)] = dst
        self.dirty = True
        self.load_frame(prev)
        self.refresh_progress()

    # ========================== 推理重做 ==========================
    def _probe_inference(self, frames):
        """判断本机可用的重做推理方式，返回 (kind, script_or_None, template_or_None)。

        - "json"：找到只输出标注 JSON 的推理器；
        - "video"：没有推理器，只能借助 draw_cataract_json_on_video.py 生成带框视频；
        - "none"：都不可用。
        """
        draw_script = Path(__file__).with_name("draw_cataract_json_on_video.py")
        template, _ = extract_tool_command(draw_script)
        if template:
            return "json", draw_script, template
        located = locate_inference_script(Path(__file__).parent)
        if located:
            return "json", located, None
        if draw_script.is_file():
            return "video", draw_script, None
        return "none", None, None

    def _run_inference(self, frames):
        """对指定帧区间（frames=[start, end]）重新推理，并把结果合并进当前标注。"""
        if not self.video_path:
            return False
        if len(frames) == 2 and frames[0] > frames[1]:
            frames = [frames[1], frames[0]]
        kind, script, template = self._probe_inference(frames)
        draw_script = script
        located = script
        if kind == "none":
            messagebox.showwarning(
                "未找到推理工具",
                "当前目录下没有 draw_cataract_json_on_video.py，也没有 infer_cataract.py 等推理脚本。\n"
                "请把推理脚本放到本软件同一目录，或在 draw_cataract_json_on_video.py 中提供 INFERENCE_COMMAND。")
            return False
        tmp_dir = Path(self.output_path).parent if self.output_path else Path(self.video_path).parent / ANNOTATION_SUBDIR
        tmp_dir.mkdir(parents=True, exist_ok=True)
        token = str(int(time.time() * 1000))
        json_out = tmp_dir / f".rerun_{token}.json"
        video_out = tmp_dir / f".rerun_{token}.mp4"
        start, end = int(frames[0]), int(frames[-1])

        if kind == "json" and template:
            command = template.format(video=self.video_path, start=start, end=end,
                                      output=json_out, output_dir=json_out.parent, video_stem=Path(self.video_path).stem)
            if not any(ph in template for ph in ("{output}", "{output_dir}")):
                command += f' --output "{json_out.parent}"'
            if not any(ph in template for ph in ("{start}", "{end}")):
                command += f" --start-frame {start} --end-frame {end}"
        elif kind == "json":
            command = (f'"{sys.executable}" "{script}" --video "{self.video_path}" --output "{json_out.parent}" '
                       f'--start-frame {start} --end-frame {end}')
        else:
            if not self.output_path or not Path(self.output_path).is_file():
                messagebox.showinfo(
                    "需要先保存",
                    "当前没有推理器，只能先由本软件把现有人工校正结果导出为带框视频。\n\n"
                    "为得到更好的结果，建议把推理脚本放到本软件同目录（infer_cataract.py），"
                    "或在 draw_cataract_json_on_video.py 中提供 INFERENCE_COMMAND。")
                return False
            command = (f'"{sys.executable}" "{draw_script}" --video "{self.video_path}" --json "{self.output_path}" '
                       f'--output "{tmp_dir}" --start-frame {start} --end-frame {end} --overwrite')

        dlg = tk.Toplevel(self.root)
        dlg.title("确认重新推理的命令")
        dlg.geometry("880x230")
        dlg.transient(self.root)
        hint = ("将调用推理器，只输出帧 " if kind == "json" else "将以当前人工标注生成带框视频并重新识别帧 ") + f"{start}～{end}（0-based）"
        ttk.Label(dlg, text=hint + "，结果合并到当前标注；现有标注在合并前不受影响。", wraplength=840).pack(
            anchor="w", padx=10, pady=8)
        text = tk.Text(dlg, height=4, wrap="word")
        text.pack(fill="both", expand=True, padx=10)
        text.insert("1.0", command)
        result = {}
        btns = ttk.Frame(dlg)
        btns.pack(fill="x", padx=10, pady=8)
        ttk.Button(btns, text="取消", command=dlg.destroy).pack(side="right")
        ttk.Button(btns, text="执行", command=lambda: (result.update(ok=True), dlg.destroy())).pack(side="right", padx=6)
        self.root.wait_window(dlg)
        if not result.get("ok"):
            return False
        cmd_list = shlex.split(command, posix=(os.name != "nt"))
        try:
            self.status.config(text="正在重新推理，请稍候……")
            self.root.update_idletasks()
            proc = subprocess.run(cmd_list, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", cwd=str(Path(located).parent))
        except Exception as exc:
            messagebox.showerror("推理失败", str(exc))
            return False
        output = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            messagebox.showerror("推理失败", output[-3000:])
            return False
        if kind == "json":
            if not json_out.is_file():
                # 部分推理器按视频名输出 JSON 到目录中，这里兼容查找。
                produced = sorted(tmp_dir.glob(".rerun_*.json")) or sorted(
                    Path(json_out.parent).glob(f"{Path(self.video_path).stem}*.json"))
                if not produced:
                    messagebox.showerror("推理失败", "推理命令执行成功，但未生成 JSON 结果文件。\n" + output[-1500:])
                    return False
                produced_path = produced[0]
            else:
                produced_path = json_out
            with open(produced_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            try:
                produced_path.unlink()
            except OSError:
                pass
        else:
            if not video_out.is_file():
                messagebox.showerror("推理失败", "未生成带框视频。\n" + output[-1500:])
                return False
            payload = {"frames": self.infer_boxes_from_video(video_out, list(range(start, end + 1)))}
            try:
                video_out.unlink()
            except OSError:
                pass

        merged = 0
        for fid, raw in self._iter_raw_frames(payload.get("frames")):
            self._push_undo(self._snapshot(fid))
            fr = self._normalize_frame(raw, fid)
            self.annotations[str(fid)] = fr
            merged += 1
        self.dirty = True
        self._load_frame_without_commit(self.frame_id)
        self.refresh_progress()
        self.status.config(text=f"重新推理完成，已更新 {merged} 帧（可 Ctrl+Z 撤销单帧结果）。")
        return True

    def infer_boxes_from_video(self, video_path, frames):
        """推理工具只能输出视频时：截取目标帧，用绿色参考框定位重新预测（脚本内的演示画框为轴对齐矩形）。"""
        results = []
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            messagebox.showerror("读取失败", "无法打开推理输出视频。")
            return results
        wanted = set(frames)
        idx = 0
        self.root.update_idletasks()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in wanted:
                items, _ = self.detect_reference_boxes(frame)
                if items:
                    results.append({"frame_index": idx,
                                    "timestamp_seconds": round(idx / self.fps, 3) if self.fps else None,
                                    "phase": self._phase_at(idx),
                                    "incisions": [new_incision(box=box, index=i + 1, annotation_source="AI重新推理")
                                                  for i, box in enumerate(items)]})
                if idx % 20 == 0:
                    self.status.config(text=f"正在从推理视频提取框：帧 {idx}")
                    self.root.update_idletasks()
            idx += 1
        cap.release()
        return results

    @staticmethod
    def detect_reference_boxes(frame):
        """检测 DEMO_BOX_COLOR 颜色的矩形边框（由 draw_cataract_json_on_video.py 绘制）。"""
        lo = np.array(DEMO_BOX_COLOR_BGR, dtype=np.int16) - 60
        hi = np.array(DEMO_BOX_COLOR_BGR, dtype=np.int16) + 60
        b, g, r = frame[:, :, 0].astype(np.int16), frame[:, :, 1].astype(np.int16), frame[:, :, 2].astype(np.int16)
        mask = (((b >= lo[0]) & (b <= hi[0])) & ((g >= lo[1]) & (g <= hi[1])) & ((r >= lo[2]) & (r <= hi[2])))
        mask = (mask.astype(np.uint8)) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 10 or h < 10 or w > frame.shape[1] * 0.95 or h > frame.shape[0] * 0.95:
                continue
            if cv2.contourArea(cnt) < 0.5 * w * h:
                continue  # 只有边框轮廓，面积远小于外接矩形
            box = normalize_box([x, y, x + w, y + h])
            if box and balance_box_by_color(frame, box, DEMO_BOX_COLOR_BGR):
                boxes.append(box)
        return boxes


    @staticmethod
    def _iter_raw_frames(raws):
        if isinstance(raws, list):
            for i, item in enumerate(raws):
                yield as_int((item or {}).get("frame_index", (item or {}).get("frame_id", i)), i), item
        elif isinstance(raws, dict):
            for key, item in raws.items():
                yield as_int((item or {}).get("frame_index", (item or {}).get("frame_id", key)), 0), item

    def rerun_inference_single_frame(self):
        if self.cap is None:
            return
        start = self._neighbor_with_boxes(-1)
        start = max(0, start) if start is not None and self.frame_id - start <= 60 else self.frame_id
        self._run_inference([start, self.frame_id])

    def rerun_inference_all(self):
        if self.cap is None:
            return
        if not messagebox.askyesno("确认", "对全片重新推理并用结果替换现有逐帧标注？\n（可撤销单帧，但建议先保存一份备份）"):
            return
        self._run_inference([0, max(0, self.total_frames - 1)])

    # ========================== 阶段与评分 ==========================
    def _on_phase_end_manual_change(self, *_):
        if not self._phase_start_trace_guard:
            self._phase_end_auto = False

    def _on_phase_start_changed(self, *_):
        if self._phase_start_trace_guard or not getattr(self, "_phase_end_auto", True):
            return
        value = self.phase_start_var.get().strip()
        if not value:
            return
        try:
            end = text_to_seconds(value) + 10.0
            self._phase_start_trace_guard = True
            self.phase_end_var.set(seconds_to_text(end))
        except ValueError:
            pass
        finally:
            self._phase_start_trace_guard = False

    def on_frame_phase_changed(self, _event=None):
        if self.loading_controls:
            return
        if hasattr(self, "phase_tree") and not self.phase_tree.selection():
            self.phase_name_var.set(self.phase_var.get() or PHASES[0])
        self.mark_dirty()

    def _apply_auto_phase(self):
        self.phase_var.set(self._phase_at(self.frame_id))
        self._commit_current_frame()
        self.dirty = True
        self.update_frame_summary()

    def _on_valid_toggle(self):
        self._commit_current_frame()
        self.dirty = True
        self.refresh_progress()
        self.update_frame_summary()

    def _apply_selected_phase_score(self):
        """打开阶段页时，评分框默认显示该阶段已记录的分数。"""
        score = self.phase_scores.get(self.phase_name_var.get())
        if score is not None and not self.phase_score_var.get().strip():
            self.phase_score_var.set(str(score))
        if hasattr(self, "summary_text"):
            self.refresh_summary()

    def on_phase_select(self, _event=None):
        selected = self.phase_tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if idx >= len(self.phases):
            return
        p = self.phases[idx]
        self.phase_name_var.set(p.get("name", PHASES[0]))
        self.phase_start_var.set(seconds_to_text(p.get("start_seconds", 0) or 0))
        self.phase_end_var.set(seconds_to_text(p.get("end_seconds", 0) or 0))
        self._phase_end_auto = False
        score = self.phase_scores.get(p.get("name"), p.get("score"))
        self.phase_score_var.set("" if score is None else str(score))
        self.phase_comment_var.set(p.get("comment", ""))

    def clear_phase_editor(self):
        self._phase_end_auto = True
        self.phase_name_var.set(self.phase_var.get() or PHASES[0])
        self.phase_start_var.set("")
        self.phase_end_var.set("")
        self.phase_score_var.set("")
        self.phase_comment_var.set("")
        for item in self.phase_tree.selection():
            self.phase_tree.selection_remove(item)

    def upsert_phase(self):
        if self.cap is None:
            messagebox.showwarning("提示", "请先打开视频。")
            return
        try:
            start = text_to_seconds(self.phase_start_var.get())
            end = text_to_seconds(self.phase_end_var.get())
            if end <= start:
                raise ValueError("阶段结束时间必须晚于开始时间。")
            if self.fps > 0 and end > self.total_frames / self.fps + 1:
                raise ValueError("阶段结束时间超出视频时长。")
            score_text = self.phase_score_var.get().strip()
            score = float(score_text) if score_text else None
            if score is not None and not 0 <= score <= 100:
                raise ValueError("阶段评分必须在0～100之间。")
        except ValueError as exc:
            messagebox.showwarning("输入检查", str(exc))
            return
        name = self.phase_name_var.get()
        record = {"name": name, "start_seconds": round(start, 3), "end_seconds": round(end, 3),
                  "score": score, "comment": self.phase_comment_var.get().strip()}
        selected = self.phase_tree.selection()
        if selected:
            idx = int(selected[0])
            if idx < len(self.phases):
                self.phases[idx] = record
            else:
                self.phases.append(record)
        else:
            self.phases.append(record)
        self.phases.sort(key=lambda x: as_float(x.get("start_seconds"), 0) or 0)
        if score is not None and name in self.phase_scores:
            self.phase_scores[name] = score
        self.dirty = True
        self.refresh_phase_tree()
        self.refresh_summary()
        self.status.config(text=f"已更新阶段记录：{name}")

    def delete_phase(self):
        selected = self.phase_tree.selection()
        if not selected:
            messagebox.showinfo("提示", "请先选择要删除的阶段记录。")
            return
        idx = int(selected[0])
        if idx < len(self.phases) and messagebox.askyesno("确认删除", "删除选中的阶段记录？"):
            self.phases.pop(idx)
            self.dirty = True
            self.refresh_phase_tree()
            self.refresh_summary()
            self.clear_phase_editor()

    def goto_phase_start(self):
        selected = self.phase_tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if idx < len(self.phases) and self.fps > 0:
            self.tabs.select(self.frame_tab)
            self.goto_frame(round((as_float(self.phases[idx].get("start_seconds"), 0) or 0) * self.fps))

    def apply_timeline_to_frames(self):
        if not self.phases:
            messagebox.showinfo("提示", "没有阶段记录。")
            return
        if not messagebox.askyesno("确认", "按阶段时间线重写所有标注帧的“阶段”字段？"):
            return
        for fid, fr in self.annotations.items():
            fr["phase"] = self._phase_at(int(fid))
        self.dirty = True
        self._load_annotation_into_controls()
        self.render()
        self.update_frame_summary()
        self.status.config(text="已按阶段时间线重写逐帧阶段。")

    def refresh_phase_tree(self):
        if not hasattr(self, "phase_tree"):
            return
        for item in self.phase_tree.get_children():
            self.phase_tree.delete(item)
        for i, p in enumerate(self.phases):
            score = self.phase_scores.get(p.get("name"))
            if score is None:
                score = p.get("score")
            self.phase_tree.insert("", "end", iid=str(i), values=(
                p.get("name", ""), seconds_to_text(as_float(p.get("start_seconds"), 0) or 0),
                seconds_to_text(as_float(p.get("end_seconds"), 0) or 0),
                "" if score is None else f"{float(score):.1f}", p.get("comment", "")))

    # ========================== 异常事件 ==========================
    def on_event_select(self, _event=None):
        selected = self.event_tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if idx >= len(self.events):
            return
        e = self.events[idx]
        self.event_phase_var.set(e.get("phase", PHASES[0]))
        self.event_start_var.set(seconds_to_text(as_float(e.get("start_seconds"), 0) or 0))
        self.event_end_var.set(seconds_to_text(as_float(e.get("end_seconds"), 0) or 0))
        self.event_type_var.set(e.get("type", EVENT_TYPES[0]))
        self.event_severity_var.set(e.get("severity", "一般"))
        self.event_corrected_var.set(e.get("corrected", "无法判断"))
        self.event_impact_var.set(e.get("impact", "无法判断"))
        self.event_note_var.set(e.get("description", ""))

    def clear_event_editor(self):
        self.event_phase_var.set(PHASES[0])
        self.event_start_var.set("")
        self.event_end_var.set("")
        self.event_type_var.set(EVENT_TYPES[0])
        self.event_severity_var.set("一般")
        self.event_corrected_var.set("是")
        self.event_impact_var.set("无法判断")
        self.event_note_var.set("")
        for item in self.event_tree.selection():
            self.event_tree.selection_remove(item)

    def upsert_event(self):
        if self.cap is None:
            messagebox.showwarning("提示", "请先打开视频。")
            return
        try:
            start = text_to_seconds(self.event_start_var.get())
            end = text_to_seconds(self.event_end_var.get())
            if end < start:
                raise ValueError("异常结束时间不能早于开始时间。")
            if self.fps > 0 and end > self.total_frames / self.fps + 1:
                raise ValueError("异常结束时间超出视频时长。")
        except ValueError as exc:
            messagebox.showwarning("输入检查", str(exc))
            return
        record = {
            "phase": self.event_phase_var.get(),
            "start_seconds": round(start, 3), "end_seconds": round(end, 3),
            "type": self.event_type_var.get(), "severity": self.event_severity_var.get(),
            "corrected": self.event_corrected_var.get(), "impact": self.event_impact_var.get(),
            "description": self.event_note_var.get().strip(),
        }
        selected = self.event_tree.selection()
        if selected:
            idx = int(selected[0])
            if idx < len(self.events):
                self.events[idx] = record
            else:
                self.events.append(record)
        else:
            self.events.append(record)
        self.events.sort(key=lambda x: as_float(x.get("start_seconds"), 0) or 0)
        self.dirty = True
        self.refresh_event_tree()
        self.refresh_summary()
        self.status.config(text=f"已记录异常事件：{record['type']}")

    def delete_event(self):
        selected = self.event_tree.selection()
        if not selected:
            messagebox.showinfo("提示", "请先选择要删除的异常事件。")
            return
        idx = int(selected[0])
        if idx < len(self.events) and messagebox.askyesno("确认删除", "删除选中的异常事件？"):
            self.events.pop(idx)
            self.dirty = True
            self.refresh_event_tree()
            self.refresh_summary()
            self.clear_event_editor()

    def refresh_event_tree(self):
        if not hasattr(self, "event_tree"):
            return
        for item in self.event_tree.get_children():
            self.event_tree.delete(item)
        for i, e in enumerate(self.events):
            self.event_tree.insert("", "end", iid=str(i), values=(
                e.get("phase", ""), seconds_to_text(as_float(e.get("start_seconds"), 0) or 0),
                seconds_to_text(as_float(e.get("end_seconds"), 0) or 0), e.get("type", ""),
                e.get("severity", ""), e.get("corrected", "")))

    def goto_event_start(self):
        selected = self.event_tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if idx < len(self.events) and self.fps > 0:
            self.tabs.select(self.frame_tab)
            self.goto_frame(round((as_float(self.events[idx].get("start_seconds"), 0) or 0) * self.fps))

    # ========================== 评分与保存 ==========================
    def calculate_total_score(self):
        rated = [float(v) for v in self.phase_scores.values() if v is not None]
        total = sum(1 for v in self.phase_scores.values())
        if not rated:
            return None, 0, total
        return sum(rated) / len(rated), len(rated), total

    def refresh_progress(self):
        if not hasattr(self, "progress_bar"):
            return
        annotated = list(self.annotations.values())
        with_boxes = [fr for fr in annotated if fr.get("incisions")]
        confirmed = [fr for fr in with_boxes if fr.get("annotation_quality", {}).get("is_valid")]
        self.progress_bar.config(maximum=max(1, len(with_boxes)), value=len(confirmed))
        self.progress_label.config(
            text=f"人工确认：{len(confirmed)} / 带框 {len(with_boxes)} 帧（标注帧 {len(annotated)}）")

    def refresh_summary(self):
        if not hasattr(self, "summary_text"):
            return
        score, rated_n, total_n = self.calculate_total_score()
        if score is None:
            self.total_score_label.config(text="综合得分：尚未评分")
        else:
            self.total_score_label.config(text=f"综合得分：{score:.2f} / 100（{rated_n}/{total_n} 个阶段已评分）")
        lines = ["一、阶段评分", f"已评分阶段：{rated_n} / {total_n}",
                 "计算规则：仅对已填写评分的阶段计算算术平均，各阶段等权；未评分不计为0分。"]
        for name in PHASES:
            value = self.phase_scores.get(name)
            lines.append(f"  - {name}：{'未评分' if value is None else f'{float(value):.1f}分'}")
        lines += ["", "二、阶段时间记录", f"阶段记录数量：{len(self.phases)}"]
        for p in self.phases:
            lines.append(f'  - {p.get("name")}（{seconds_to_text(as_float(p.get("start_seconds"), 0) or 0)}～'
                         f'{seconds_to_text(as_float(p.get("end_seconds"), 0) or 0)}）')
        lines += ["", "三、切口框标注统计"]
        total_boxes = sum(len(fr.get("incisions") or []) for fr in self.annotations.values())
        auto_boxes = sum(1 for fr in self.annotations.values() for inc in fr.get("incisions") or []
                         if inc.get("model_confidence") is not None)
        empty_boxes = sum(1 for fr in self.annotations.values() for inc in fr.get("incisions") or []
                          if inc.get("bbox") is None)
        confirmed = sum(1 for fr in self.annotations.values()
                        if fr.get("incisions") and fr.get("annotation_quality", {}).get("is_valid"))
        lines += [f"标注帧：{len(self.annotations)}  带框帧：{sum(1 for fr in self.annotations.values() if fr.get('incisions'))}",
                  f"框总数：{total_boxes}（其中来自 AI 推理：{auto_boxes}，尚未绘制矩形：{empty_boxes}）",
                  f"人工已确认帧：{confirmed}"]
        lines += ["", "四、异常事件统计", f"异常事件总数：{len(self.events)}"]
        for severity in SEVERITIES:
            count = sum(1 for e in self.events if e.get("severity") == severity)
            if count:
                lines.append(f"  - {severity}：{count}项")
        for e in self.events:
            lines.append(f'  - [{seconds_to_text(as_float(e.get("start_seconds"), 0) or 0)}～'
                         f'{seconds_to_text(as_float(e.get("end_seconds"), 0) or 0)}] '
                         f'{e.get("phase")} / {e.get("type")} / {e.get("severity")} / 是否纠正：{e.get("corrected")}')
        lines += ["", "五、评分解释",
                  "本软件仅记录医生人工评分并计算汇总分；不自动识别操作失误，也不按异常事件数量或严重程度自动扣分。"]
        self.summary_text.delete("1.0", "end")
        self.summary_text.insert("1.0", "\n".join(lines))

    def update_frame_summary(self):
        if not hasattr(self, "frame_summary"):
            return
        inc = self.selected_incision
        box = normalize_box(inc.get("bbox")) if inc else None
        lines = [
            f"帧号：{self.frame_id}",
            f"时间：{seconds_to_text(self.current_time())}",
            f"阶段：{self.phase_var.get()}",
            f"本帧框数：{len(self.incision_items)}",
            f"其中未绘制矩形：{sum(1 for it in self.incision_items if not it.get('bbox'))}",
        ]
        if inc is not None:
            center = inc.get("center") or box_center(box)
            lines += [
                f"当前框：{inc.get('id', '')}",
                "矩形：" + (f"[{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]" if box else "未绘制"),
                "中心：" + (f"({center[0]:.1f}, {center[1]:.1f})" if center else "-"),
                f"来源：{inc.get('annotation_source', '')}"
                + (f"  置信度：{inc.get('model_confidence')}" if inc.get("model_confidence") is not None else ""),
            ]
        lines += [f"已确认：{'是' if self.mark_valid_var.get() else '否'}",
                  f"尚未保存的修改：{'是' if self.dirty else '否'}"]
        self.frame_summary.config(state="normal")
        self.frame_summary.delete("1.0", "end")
        self.frame_summary.insert("1.0", "\n".join(lines))
        self.frame_summary.config(state="disabled")

    def on_close(self):
        if self.cap is not None and self.dirty:
            answer = messagebox.askyesnocancel("退出软件", "当前有尚未保存的修改，是否先保存？")
            if answer is None:
                return
            if answer:
                self.save_json()
        self._close_cap()
        self.root.destroy()


def balance_box_by_color(frame, box, color_bgr):
    """核对矩形四条边附近确实存在演示框颜色，排除零散噪点形成的伪框。"""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h, w = frame.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
    tol = 80
    target = np.array(color_bgr, dtype=np.int16)

    def has_color(region):
        if region.size == 0:
            return False
        diff = np.abs(region.astype(np.int16) - target).max(axis=2)
        return bool((diff <= tol).any())

    pad = 3
    top = frame[max(0, y1 - pad):y1 + pad + 1, x1:x2 + 1]
    bottom = frame[max(0, y2 - pad):y2 + pad + 1, x1:x2 + 1]
    left = frame[y1:y2 + 1, max(0, x1 - pad):x1 + pad + 1]
    right = frame[y1:y2 + 1, max(0, x2 - pad):x2 + pad + 1]
    return sum(has_color(part) for part in (top, bottom, left, right)) >= 3


def main():
    import argparse
    parser = argparse.ArgumentParser(description="白内障手术视频标注与质量评价工具 V3.0")
    parser.add_argument("path", nargs="?", help="可选：启动时自动打开的视频或标注 JSON 文件")
    parser.add_argument("--video", help="启动时自动打开的视频")
    parser.add_argument("--json", dest="json_path", help="启动时自动加载的标注 JSON")
    args = parser.parse_args()

    root = tk.Tk()
    app = CataractAnnotator(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)

    def _open():
        try:
            if args.video:
                app._load_video(args.video, json_path=args.json_path)
            elif args.json_path:
                with open(args.json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                video = app._guess_video(payload, args.json_path)
                if video:
                    app._load_video(video, json_path=args.json_path)
            elif args.path:
                p = Path(args.path)
                if p.suffix.lower() == ".json":
                    with open(p, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                    video = app._guess_video(payload, str(p))
                    if video:
                        app._load_video(video, json_path=str(p))
                    else:
                        messagebox.showwarning("提示", "未找到该标注对应的视频，请手动打开视频。")
                else:
                    app._load_video(str(p))
        except Exception as exc:
            messagebox.showerror("打开失败", str(exc))

    root.after(150, _open)
    root.mainloop()


if __name__ == "__main__":
    main()
