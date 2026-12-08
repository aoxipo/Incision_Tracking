
import json
import argparse
from pathlib import Path


def modify_incision_id(
    json_path,
    start_frame,
    end_frame,
    target_id,
    output_path=None
):
    json_path = Path(json_path)

    if output_path is None:
        output_path = json_path.with_name(
            json_path.stem + "_modified.json"
        )
    else:
        output_path = Path(output_path)

    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("帧号范围不合法")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_modified = 0
    affected_frames = 0

    for frame in data.get("frames", []):

        frame_index = int(frame["frame_index"])

        # 判断帧号是否在指定范围内
        if not (start_frame <= frame_index <= end_frame):
            continue

        incisions = frame.get("incisions", [])

        if not incisions:
            continue

        affected_frames += 1

        for incision in incisions:
            if incision.get("id") != target_id:
                incision["id"] = target_id
                total_modified += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("=" * 50)
    print("切口 ID 修改完成")
    print(f"修改帧号：{start_frame} ~ {end_frame}")
    print(f"目标 ID：{target_id}")
    print(f"涉及帧数：{affected_frames}")
    print(f"修改标注数：{total_modified}")
    print(f"输出文件：{output_path}")
    print("=" * 50)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="根据指定帧号范围修改切口 ID"
    )

    parser.add_argument("--json", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--output", default=None)

    args = parser.parse_args()

    modify_incision_id(
        args.json,
        args.start,
        args.end,
        args.id,
        args.output
    )
