# Q1 数据集 Viser 回放

## 启动

在 GMR 根目录安装可视化依赖并启动服务。默认模型为仓库内的 `assets/q1/q1_contact_v2.xml`。

```bash
uv sync --extra viewer
.venv/bin/python scripts/view_q1_dataset.py \
  --motion-dir outputs/bones_q1 \
  --host 127.0.0.1 --port 8135 --wait
```

需要单独指定目录或模型时使用相应参数。

```bash
.venv/bin/python scripts/view_q1_dataset.py \
  --motion-dir /data/zhangyu/DATASET/bones-seed/q1_gmr \
  --catalog /data/zhangyu/DATASET/bones-seed/q1_gmr/catalog.jsonl \
  --model assets/q1/q1_contact_v2.xml \
  --clip 230315 \
  --host 127.0.0.1 --port 8135 --wait --paused
```

本地浏览器通过 SSH 转发访问服务器端口。

```bash
ssh -N -L 8135:127.0.0.1:8135 Zike
```

浏览器打开 `http://localhost:8135`。

Zike 的 CPU 重定向与回放环境可用精简安装命令。

```bash
uv sync --no-default-groups --extra viewer
```

## 界面

- **Controls / Camera** 提供 root 平移跟随和相机复位。跟随保留浏览器当前的观察角度与距离。
- **Controls / Status** 显示实际加载文件、模型、播放状态及加载错误。
- **Controls / Playback** 提供播放、暂停、逐原始帧前进、重播、倍率和循环。
- **Controls / Replay** 支持名称或动作关键词搜索、数据分组、质量筛选及时间轴。选择候选后点击 **Load selected clip** 加载。**Refresh dataset** 可读取后台新增的已完成片段。
- **Visualization / Motion overlays** 可显示 Q1 root 轨迹、root 坐标轴、记录的人体骨架与 IK 目标。人体保留原始米制尺寸，通过独立侧向显示偏移与 Q1 并排比较。
- **Visualization / Scene** 可切换模型视觉网格、碰撞几何与地面网格。
- **Visualization / Display Quality** 显示服务端姿态发布频率，并允许调整 5–32 Hz 发布上限。

时间轴按记录的时间戳推进。显示使用 MuJoCo 正向运动学重建关节姿态。每帧 QC、误差与穿地指标来自导出文件，可查看具体触发的检查项。动力学可行性需要后续 tracker 仿真验证。

## 文件格式

首选 NPZ 文件，所有帧采用同一 Z-up 米制世界坐标系。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `root_pos` | `[T, 3]` | Q1 root 世界位置 |
| `root_quat_wxyz` | `[T, 4]` | Q1 root 四元数，WXYZ 顺序 |
| `joint_pos` | `[T, 22]` | 关节角，弧度 |
| `joint_names` | `[22]` | 关节名，加载时据此对齐模型顺序 |
| `fps` | 标量 | 记录帧率 |
| `timestamps` | `[T]`，可选 | 严格递增的秒制时间戳 |
| `quality_ok` | `[T]`，可选 | 记录的逐帧质量标志 |
| `quality_*` | `[T]`，可选 | 各检查项的逐帧布尔标志 |
| `source_positions` | `[T, J, 3]`，可选 | 原始人体骨架位置 |
| `source_parents` | `[J]`，可选 | 人体骨架父节点索引，根节点为 `-1` |
| `target_positions` | `[T, K, 3]`，可选 | 记录的 Q1 IK 目标位置 |

同名 JSON sidecar 可提供来源、描述、处理配置及汇总统计。`catalog.jsonl` 的每行记录支持 `output_relative`、`source_relative`、`status` 和 `quality_ok_fraction`。只有有效的已完成文件进入列表。质量筛选中，全部帧通过 QC 的片段归入 **Passed**，其余归入 **Needs review**。没有 catalog 时按目录递归索引文件。

已有可信 GMR PKL 的 `root_pos`、`root_rot`、`dof_pos` 格式也可加载。旧 Q1 导出的 `root_rot` 默认按 XYZW 解释，带有 `quaternion_order` 时使用显式声明的顺序。

## 资源开销

姿态数组按片段延迟加载，同时最多读取一个候选片段。静态网格只发送一次，后续更新姿态。默认 `--visual-mesh-faces 0` 使用完整视觉网格。可显式指定每个几何的显示三角面上限以降低浏览器开销。Q1 的复杂外壳在较低面数下会产生破面，查看模型外观时应使用默认完整网格。网格简化只作用于浏览器显示。

`--wait` 在浏览器断开时冻结回放时钟。服务强制使用 `MUJOCO_GL=disable`，通过浏览器 WebGL 显示。
