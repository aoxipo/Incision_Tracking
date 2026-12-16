# 白内障手术切口标注工具集（Tools）

本目录下的脚本覆盖“人工标注 / 预标注 → 标注校正与补全 → 数据集转换 / 可视化检查”的完整流程。

## 环境依赖

```bash
pip install opencv-python pillow
# 仅 YOLO 推理脚本需要：
pip install ultralytics
```

- 标注软件使用 tkinter（Python 自带）。
- 所有命令均在仓库根目录 `labelme-vedio/` 下执行（示例路径请替换成你的实际路径）。

---

## 脚本一览

### 1. `cataract_surgery_annotator.py` — 视频标注与人工校正 GUI

- **功能**：打开视频与标注 JSON，逐帧标注/校正切口矩形框。中心点自动取矩形中心，无需单独标注。
  支持多切口、复制粘贴（Ctrl+C/Ctrl+V）、删除框（Backspace/Delete）、撤销重做、滚轮切换帧（Shift=10 帧、Ctrl=1 秒）、
  低置信度 AI 框提示、阶段时间与评分、异常事件记录、综合评价、保存。
- **执行命令**：
  ```bash
  python cataract_surgery_annotator.py
  # 或启动时直接打开视频 / 标注 JSON
  python cataract_surgery_annotator.py --video "D:/data/手术视频.mp4" --json "D:/data/手术视频_标注.json"
  python cataract_surgery_annotator.py "D:/data/手术视频_标注.json"
  ```
- **说明**：无参数时在界面中点击「打开手术视频」/「打开标注文件」。
  标注默认保存为视频同目录（或 `标注/` 子目录）下的 `视频名_标注.json`；也可在界面中另选 JSON 打开，当前帧会刷新为新文件数据。

### 2. `Code/yolo/yolo_video_to_v22_json.py` — YOLO 视频推理生成预标注 JSON

- **功能**：用训练好的 YOLO 权重对整段视频逐帧推理，输出标注软件可读取的 JSON 预标注
  （`annotation_source="YOLO预标注"`，包含 `center`、`bbox`、`contour`、`model_confidence` 等）。
- **执行命令**：
  ```bash
  python Code/yolo/yolo_video_to_v22_json.py ^
      --video "D:/data/手术视频.mp4" ^
      --weights "runs/detect/train/weights/best.pt" ^
      --conf 0.25 ^
      --imgsz 640 ^
      --overwrite
  ```
  默认输出 `视频同目录/视频名_标注.json`。常用可选参数：`--output`、`--iou`、`--device 0`、`--class-id 0`、`--frame-step 1`、`--half`。

### 3. `inc_fix_by_time.py` — 按帧号范围统一修改切口 ID

- **功能**：把指定帧区间 `[start, end]` 内所有切口的 `id` 统一改成 `--id` 指定的值
  （例如按时间把某些帧归到 `切口_001` / `切口_002`）。
- **执行命令**：
  ```bash
  python inc_fix_by_time.py --json "D:/data/手术视频_标注.json" --start 100 --end 300 --id 切口_002
  # 可选指定输出文件，默认：<输入名>_modified.json
  python inc_fix_by_time.py --json in.json --start 100 --end 300 --id 切口_002 --output out.json
  ```

### 4. `merge_duplicate_incisions.py` — 合并同帧内重复切口

- **功能**：同一帧中若同一个 `id`（如 `切口_001`）出现多条记录，则合并为 1 条：
  - 中心 `center` 的 x、y 取各条均值；
  - 宽高 w、h 取各条 bbox 宽高均值，再按均值中心重建 `bbox`；
  - 其他属性沿用该组第一条记录。
  同帧内不重复的切口与其他字段保持不变。
- **执行命令**：
  ```bash
  python merge_duplicate_incisions.py --json "D:/data/手术视频_标注.json"
  # 可选输出，默认：<输入名>_merged.json
  python merge_duplicate_incisions.py --json in.json --output out.json
  ```

### 5. `opt_track.py` — 光流跟踪补全中间帧切口位置

- **功能**：以已有切口标注为锚点（按切口 ID 收集，默认取标注数最多的前 2 个 ID），利用 LK 光流
  在相邻锚点之间补全中间帧的位置和尺寸（预测帧 `annotation_source="自动跟踪"`）。
  支持只处理指定帧范围。
- **执行命令**：
  ```bash
  python opt_track.py --video "D:/data/手术视频.mp4" --json "D:/data/手术视频_标注.json"
  # 只处理第 100~500 帧（0-based，含两端）；默认 --start-frame 0 --end-frame -1 表示全片
  python opt_track.py --video "D:/data/手术视频.mp4" --json in.json --start-frame 100 --end-frame 500
  ```
  常用可选参数：`--roi-radius 12`、`--max-gap 500`、`--min-anchor-conf 0.5`、`--max-step 100`、`--min-confidence 0`。
  默认输出：`<输入名>_tracked.json`。

### 6. `convert_cataract_yolo11.py` — 标注 JSON 转 YOLO11 数据集

- **功能**：从标注 JSON 中提取有效可见切口，抽取对应视频帧，生成 YOLO11 的 `detect`（检测框）
  或 `segment`（实例分割轮廓）数据集（`images/`、`labels/`、`dataset.yaml`，默认按帧划分 train/val）。
- **执行命令**：
  ```bash
  # 检测框数据集（默认）
  python convert_cataract_yolo11.py "D:/data/手术视频.mp4" --task detect --val-ratio 0.2 --overwrite
  # 分割数据集
  python convert_cataract_yolo11.py "D:/data/手术视频.mp4" --task segment --val-ratio 0.2 --overwrite
  ```
  默认从视频同目录寻找 `视频名_标注.json`，也可用 `--json` 指定；
  默认输出 `视频名_yolo11_dataset/`，也可用 `--output` 指定。
  默认只导出“清晰可见/部分可见”且 `location_source="直接观察"` 的切口；`--include-inferred` 可包含推断位置。
  > 注意：该脚本当前要求标注 JSON 的 `frames` 为 **字典** 格式（V2.x 结构），
  > 如果使用新版软件保存的数组格式，请先确认 `frames` 结构或做相应转换。

### 7. `draw_cataract_json_on_video.py` — 将标注绘制到视频（可视化检查）

- **功能**：把标注 JSON 中的框、中心点、轮廓、ID、置信度叠加绘制到原视频上，输出 `原视频名_track.mp4`，
  用于快速检查标注质量或生成演示视频。支持中文字体与中文路径。
- **执行命令**：
  ```bash
  python draw_cataract_json_on_video.py ^
      --video "D:/data/手术视频.mp4" ^
      --json "D:/data/手术视频_标注.json" ^
      --output "D:/data/可视化结果" ^
      --show-confidence --show-box --show-center --overwrite
  ```
  常用可选参数：`--start-frame 0`、`--end-frame -1`、`--show-contour / --no-show-contour`、
  `--show-id / --no-show-id`、`--fourcc mp4v`、`--overwrite`。

---

## 推荐执行顺序

```
① 标注 / 预标注
   ├─ 新数据：用 cataract_surgery_annotator.py 手动标注
   └─ 已有模型：Code/yolo/yolo_video_to_v22_json.py 生成 AI 预标注
                    │
                    ▼
② cataract_surgery_annotator.py 人工校正 AI 预标注
   （打开视频+JSON，修正框、阶段、评分等，保存）
                    │
                    ▼
③ inc_fix_by_time.py（可选）按帧范围统一切口 ID（例如右侧切口统一改为 切口_002）
                    │
                    ▼
④ merge_duplicate_incisions.py 合并同帧内重复 ID 的切口（取均值）
                    │
                    ▼
⑤ opt_track.py 用光流补全稀疏锚点之间的中间帧位置（可按帧范围分段处理）
                    │
                    ▼
⑥ merge_duplicate_incisions.py（可选）再次合并 opt_track 后可能出现的重复 ID
   → cataract_surgery_annotator.py 回归检查、最终人工确认并保存
                    │
                    ▼
⑦ convert_cataract_yolo11.py 转成 YOLO11 数据集用于训练
                    │
                    ▼
⑧ draw_cataract_json_on_video.py 可视化输出视频，做最终检查/演示
```

**顺序说明**
1. 先人工校正或用 AI 生成预标注，保证锚点（框）准确。
2. `inc_fix_by_time.py` 统一 ID 会制造同帧重复 ID，所以放在 `merge_duplicate_incisions.py` 之前。
3. `opt_track.py` 依赖正确的锚点位置与 ID，应放在 ID 修正、重复合并之后；它只补全锚点之间的中间帧。
4. `opt_track.py` 补全后建议再合并一次重复切口并回到标注软件复核。
5. `convert_cataract_yolo11.py` 用于把最终标注转为训练数据集；`draw_cataract_json_on_video.py`
   可在任意阶段用于可视化核对结果。

## 输出文件后缀约定

| 脚本 | 默认输出 |
|---|---|
| `cataract_surgery_annotator.py` | `视频名_标注.json`（或 `标注/视频名_标注.json`） |
| `yolo_video_to_v22_json.py` | `视频名_标注.json` |
| `inc_fix_by_time.py` | `<输入名>_modified.json` |
| `merge_duplicate_incisions.py` | `<输入名>_merged.json` |
| `opt_track.py` | `<输入名>_tracked.json` |
| `convert_cataract_yolo11.py` | `视频名_yolo11_dataset/` |
| `draw_cataract_json_on_video.py` | `输出目录/视频名_track.mp4` |
