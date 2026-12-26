[![FlowRUA · 双工流式控制](assets/flowrua.png)](https://zihengxu-xukespear.github.io/research/rua/)

<p align="center"><a href="README.md">English</a> · <a href="https://zihengxu-xukespear.github.io/research/rua/#demo">带字幕的真机视频</a> · <a href="docs/simulation.md">仿真指南</a> · <a href="docs/hardware.md">真机指南</a> · <a href="assets/architecture.pdf">高清架构图</a></p>

**“等一下，先把笔拿出托盘。”** 操作者在机械臂动作途中改变了主意。FlowRUA 在语音开始时暂停当前计划，等转写完成后，再结合场景和当前任务阶段选择下一步。

| 先移出笔，再放绿块 | 先放绿块，再放蓝块 |
| :---: | :---: |
| [![先移出笔](assets/pen.gif)](https://zihengxu-xukespear.github.io/assets/rua/pen.mp4) | [![调整放置顺序](assets/order.gif)](https://zihengxu-xukespear.github.io/assets/rua/order.mp4) |

点击动图观看有声视频。预览经过加速，两段真机视频的中文旁白为拍摄后单独录制。第二段完整视频的画面采用 0.75 倍速。实际中断时序请看[仿真记录](https://zihengxu-xukespear.github.io/research/rua/#simulation)。

## 先在本机复现一次改令

只需 Python 3.12 和 CPU。项目自带 PiPER 模型文件、场景和五组决策记录。以下命令在 Windows PowerShell 中运行。

```powershell
git clone https://github.com/ZihengXu-Xukespear/FlowRUA.git
cd FlowRUA
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-sim.txt
.\.venv\Scripts\python.exe manip/demo.py --case 03
```

Linux 下使用下面的命令。

```bash
git clone https://github.com/ZihengXu-Xukespear/FlowRUA.git
cd FlowRUA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sim.txt
python manip/demo.py --case 03
```

第 03 项一开始要把红块放到蓝垫。仿真第 9.92 秒检测到新语音，控制器保持关节和夹爪目标。第 14.08 秒接收叠放指令，红块最终落在白块上。出现 `Physical audit: PASS` 表示接触、抬升、叠放和撤离检查通过。此模式复用已记录的指令和时刻，由 MuJoCo 从初始状态重新计算运动和接触。

- 想看实时渲染窗口，在命令后加 `--viewer`，需要可用的桌面 OpenGL 环境。
- 想一次跑完五项，把 `--case 03` 换成 `--case all`。
- 想看完整视频，可选择[改落点](https://zihengxu-xukespear.github.io/assets/rua/01.mp4)、[在途停检](https://zihengxu-xukespear.github.io/assets/rua/02.mp4)、[叠放](https://zihengxu-xukespear.github.io/assets/rua/03.mp4)、[互换位置](https://zihengxu-xukespear.github.io/assets/rua/04.mp4)和[放置后按键](https://zihengxu-xukespear.github.io/assets/rua/05.mp4)。

## 重新跑语音识别和模型推理

[![架构图](assets/architecture.png)](assets/architecture.pdf)

[可编辑 PowerPoint](assets/architecture.pptx) · [方法说明](https://zihengxu-xukespear.github.io/research/rua/#method)

语音线程按 20 毫秒一段处理音频。中间结果供显示，最终结果才进入模型。模型接收画面、转写和任务状态，返回有限集合里的动作标签。本地控制器检查物体、目标和阶段，然后生成关节轨迹。仿真直接使用物体位姿和接触反馈，物理工作站另需相机标定与现场实测轨迹。

公开版适配了支持图片输入的 OpenAI 兼容接口。请先在可信服务上部署模型。假设远程服务监听 8000 端口，在独立终端中建立转发，并保持它运行。用自己的 SSH 账号和主机名替换示例。

```powershell
ssh -N -L 18973:127.0.0.1:8000 user@your-server
```

回到项目终端，设置服务实际提供的模型名。若需要认证，用本机环境变量 `FLOWRUA_API_KEY` 提供。以下命令逐段读取仓库内的英文语音样本，运行新一轮本地识别及远程推理。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-asr.txt
$env:FLOWRUA_API_URL = 'http://127.0.0.1:18973/v1'
$env:FLOWRUA_MODEL = 'Qwen3.6-35B-A3B'
.\.venv\Scripts\python.exe manip/record.py 03
```

首次使用 Whisper 可能下载语音模型。生成文件默认写入 `out/live/03`，重跑时可将 `FLOWRUA_RUNS_DIR` 指向新的目录。双视角、渲染及复现实验见[仿真指南](docs/simulation.md)。

## 启动真机工作站

在 Windows 上为真机创建独立的 Python 3.11 环境。接好全局和腕部 RealSense，先查询序列号。

```powershell
py -3.11 -m venv .venv-hw
.\.venv-hw\Scripts\python.exe -m pip install -r hardware/requirements.txt
.\.venv-hw\Scripts\python.exe -c "import sys; sys.path.insert(0,'hardware'); from realsense_local import load_sdk,enumerate_devices; print(enumerate_devices(load_sdk()))"
```

把示例占位符换成设备实际序列号。语音推理沿用上面的模型配置。

```powershell
$env:FLOWRUA_GLOBAL_SERIAL = 'YOUR_FIXED_CAMERA_SERIAL'
$env:FLOWRUA_WRIST_SERIAL = 'YOUR_WRIST_CAMERA_SERIAL'
.\.venv-hw\Scripts\python.exe hardware/monitor.py
```

打开[双摄监控页](http://127.0.0.1:18635/)，在页面内启动麦克风。默认启动不连接 CAN。第三路侧视相机可通过 `FLOWRUA_THIRD_SERIAL` 指定，运行 `hardware/recording_studio.py` 打开[录制页](http://127.0.0.1:18636/)。按开始和结束保存全局、侧视两路视频，腕部仅预览。

**实机动作范围**　发布版提供蓝块、黄块抓取的本地执行流程。必须先完成对应设备的相机标定、硬件匹配和轨迹验证，再按[工作站指南](docs/hardware.md#real-station)显式载入现场配置。仓库不包含可直接下发的实机轨迹。视频里更长的任务用于展示交互设计。

## 许可证

原创代码使用 [MIT 许可证](LICENSE)。外部代码与机器人模型各自保留[第三方许可声明](THIRD_PARTY.md)。
