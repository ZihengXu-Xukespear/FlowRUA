"""Generate a local Chinese report only from audited runs, with clickable evidence."""

import hashlib
import json
import os
import statistics
from pathlib import Path

ROOT = Path(os.environ.get("FLOWRUA_DUAL_DIR", Path(__file__).resolve().parents[1] / "out" / "dual"))


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def main():
    trials = [read(f"base{cm}/verified.json") for cm in (20, 30)]
    original = read("matrix_before.json")
    corrected = read("matrix_after.json")
    assert [(r["key"], r["action"]) for r in original] == [
        (r["key"], r["action"]) for r in corrected
    ]
    assert (
        len(corrected) == 27 and len({(r["key"], r["action"]) for r in corrected}) == 27
    )
    assert sum(r["passed"] for r in original) == 23
    assert sum(r["accepted"] for r in corrected) == 24
    assert all(
        r["accepted"] == r["passed"] == r["exposed"] and not r["finger_table_contact"]
        for r in corrected
    )
    assert all(r["ticks"] == 0 for r in corrected if not r["accepted"])
    controls = read("base30/supersede.json")
    poses = read("side_audit/dual_summary.json")["metrics"]
    intents = read("base30intents/results.json")
    extras = read("base30extra/results.json")
    visual = read("visual30/report.json")
    assert len(intents) == 22 and len(extras) == 12 and len(visual) == 12
    for x in visual:
        assert (
            hashlib.sha256((ROOT / "visual30" / x["file"]).read_bytes()).hexdigest()
            == x["hash"]
        )
    for d, rows in [("base30intents", intents), ("base30extra", extras)]:
        for x in rows:
            assert (
                hashlib.sha256((ROOT / d / x["image"]).read_bytes()).hexdigest()
                == x["image_sha256"]
            )
    assert all(t["episodes"] == 5 and t["calls"] == 10 for t in trials)
    rt = [v * 1000 for t in trials for r in t["runs"] for v in r["model_latency_s"]]
    assert len(rt) == 20
    lines = [
        "# PiPER 双视角工具实测",
        "",
        "全局镜头在底座右侧，与底座前后齐平，高度按基座原点以上 50 cm 计算，朝向前方工作台。横向间距 20、30、40 cm 是测试假设。腕部镜头随 link6 刚性运动。两台模拟相机各输出 640 × 480 RGB 和光轴深度。两个视角在同一个物理状态渲染。真实设备的不同步、畸变和深度噪声需要单独测量。",
        "",
        "[20 / 30 / 40 cm 对比图](right_side.jpg) · [30 cm 双视角叠放视频](base30/media/03-dual.mp4) · [英语字幕](base30/media/03-dual.srt) · [模型第二轮输入](base30/03/turn2.jpg)",
        "",
        "## 语音中途改令与执行",
        "",
        "英文录音以 20 ms 为单位送入本机 Whisper，起音事件暂停轨迹，伺服保持控制目标。定稿后，配置的视觉语言模型 接收文本、场景状态和两路图像拼图，返回标签。PiPER 本地程序根据允许的标签调用动作和逆运动学。仿真使用已知物体位姿与接触反馈，未使用真实麦克风或真机。以下均为相同五项定制任务在两个机位下的重复测量。",
        "",
        "| 右侧距离 | 通过任务 | 模型调用 | 平均请求时间 | 改令等待中位数 | 关节回放采样数 | 超过 20 ms 的延迟采样 | 最大调度延迟 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in trials:
        cm = round(abs(t["global_position_m"][1]) * 100)
        lines.append(
            f"| [{cm} cm](base{cm}/verified.json) | {t['episodes']}/5 | {t['calls']} | {t['mean_response_ms']:.1f} ms | {t['median_hold_s']:.2f} s | {t['samples']} | {t['late_over_20ms']} | {t['worst_tick_lag_ms']:.0f} ms |"
        )
    lines += [
        "",
        f"20 次模型请求平均 {statistics.mean(rt):.1f} ms，中位数 {statistics.median(rt):.1f} ms。计时口径为发送最终文本到收到标签，包含网络，不含等待语音完成、识别和渲染。起音到应用回复期间保留原关节目标。调度延迟衡量仿真相对预定时刻的滞后，程序并无硬实时保证。两种机位的逐步复算均验证关节、暂停阶段、相机位姿及 JPEG 哈希。",
        "",
        "| 任务 | 初始 → 替换 | 20 cm 触发时间 | 30 cm 触发时间 | 30 cm 最大水平误差 |",
        "|---|---|---:|---:|---:|",
    ]
    for a, b, title in zip(
        trials[0]["runs"],
        trials[1]["runs"],
        ["改落点", "插入停检", "叠放", "三步换位", "送达并按键"],
        strict=True,
    ):
        assert (
            a["actions"] == b["actions"]
            and a["max_qpos_error"] == b["max_qpos_error"] == 0
        )
        lines.append(
            f"| [{title}](base30/{b['run']}/turn2.jpg) | {' → '.join(b['actions'])} | {a['interrupt_s']:.2f} s | {b['interrupt_s']:.2f} s | {max(p['max_xy_error_mm'] for p in b['placements']):.2f} mm |"
        )
    lines += [
        "",
        "## 相机遮挡",
        "",
        "| 右侧距离 | 全局红块命中 | 腕部命中 | 腕部补回 | 至少一路命中 |",
        "|---|---:|---:|---:|---:|",
    ]
    for offset, m in poses.items():
        lines.append(
            f"| {round(float(offset) * 100)} cm | {m['global']}/{m['poses']} | {m['wrist']}/{m['poses']} | {m['wrist_recovered']} | {m['joint']}/{m['poses']} |"
        )
    lines += [
        "",
        "[逐姿态结果](side_audit/paired_dual.csv) · [遮挡汇总](side_audit/summary.json) · [摄像头对照](side_audit/comparison.jpg)",
        "",
        "这 94 个姿态取自已有五条轨迹，按不同安装位置重新渲染。用仿真分割图检查首选红色候选像素是否落在红块上。至少一路命中仅衡量可见性，没有直接验证双目融合或抓取中心估计。20 cm 下红块像素更大，漏检更少。腕部测到的候选常落在物体表面，近距深度缺失会降低可用性。",
        "",
        "## 工具调用、边界与故障",
        "",
        "- [动作矩阵初测](matrix_before.json) 有 23/27 成功。白块占用的绿色或蓝色落点导致 3 次超时，另有一次高位叠放在关节 5 附近受限。修改后保留全部 27 个组合，[复测](matrix_after.json) 有 24 个可执行指令通过接触审计，3 个占用目标均在零控制步拒绝。高位远端叠放改用 5° 小倾角。误差门槛未放宽。",
        "- 主动拒绝错误阶段的改令时保持现有队列。已移动白块后不能套用初始布局再交换。工具标签为 BLUE、YELLOW、GREEN、INSPECT 加落点、STACK、SWAP、落点加 PRESS。INSPECT 测的是空中停留，未检测缺陷。",
        f"- [中英文意图](base30intents/results.json) {sum(r['correct'] for r in intents)}/22，[改写与冲突样例](base30extra/results.json) {sum(r['correct'] for r in extras)}/12。共 11 种标签，每句使用独立的只读会话和仿真配对图，文字直送以隔离语义理解。该接口中的 PICK、HOLD、CANCEL、UNKNOWN 是意图预览，不会发送电机指令。早期版本曾将中文停检归为普通暂停、将两个同时要求的落点归为蓝色，已修正提示并保留原测试记录。",
        f"- [看图辨色](visual30/report.json) {sum(r['correct'] for r in visual)}/12。只切换仿真表面颜色，问题和姿态不变，无场景文字提示或候选框。测试包含全局画面的白块下方垫色和腕部画面的夹持物颜色，模型回答后不执行动作。",
        f"- [真实请求覆盖及传感器拒绝](base30/supersede.json) 共 {len(controls['cases'])} 次改令，{sum(x['correct'] for x in controls['cases'])} 次取消旧请求并只采用新回复。{len(controls['sensor_rejections'])} 类传感器故障在模型调用前拒绝。",
        "- 本地测试通过 222 项仿真和 77 项设备逻辑测试。[上游工具审计](../tool_audit/README.md) 在 Windows 通过 122 项、失败 2 项、跳过 1 项。两个受平台影响的用例在 WSL/Linux 单独复测通过。当前 PiPER 接入 SteeringChannel、ReleaseGate 和受限动作标签。上游通用 Python 工具、finish、视觉伺服及自动防滑并未全部接入这条执行路径。",
        "",
        "## 复测入口",
        "",
        "在 manip 目录使用 python 运行脚本。dual_live.py 新实验名 --right-cm 20 或 30 会实时调用已连接的模型，输出到新的目录。dual_matrix.py after 和 dual_verify.py 20 30 在本机检查现有证据。dual_verify 读取 base20、base30 的现有轨迹。运行在线实验前先检查已有远程推理服务。",
    ]
    (ROOT / "REPORT.zh-CN.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(
        "verified",
        len(rt),
        round(statistics.mean(rt), 2),
        sum(t["samples"] for t in trials),
    )


if __name__ == "__main__":
    main()
