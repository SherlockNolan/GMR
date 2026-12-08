# BONES-SEED SOMA Uniform → Q1

当前入口使用 GMR/Mink 的两阶段加权 IK，导出 Q1 的 22 个关节和浮动根节点轨迹。

## 输入与坐标

- Zike 输入为 `/data/zhangyu/DATASET/bones-seed/soma_uniform/bvh`。
- 数据集为此前下载的 SOMA Uniform，包含原片段和镜像片段。
- BVH 的 Root 与 Hips 平移通道都参与 FK，平移通道替换对应 OFFSET 分量。
- 源单位厘米，Y 轴向上。只进行一次 `(x,y,z) → (x,-z,y)` 转换，输出米制、Z 轴向上。
- 保留源世界中的行进方向与朝向，片段起点的水平位移归零。
- 源关节局部坐标使用数据集自带的 `soma_base_skel_minimal.bvh` 标定。该文件随 Q1 资产保存，属于 BONES-SEED 数据资源，使用时遵守 [原数据许可](licenses/BONES-SEED-LICENSE.md)。
- 根据中性骨架与 Q1 的腿长确定根节点平移比例，胳膊与腿各段使用 Q1 的实际几何长度。
- 目标采样率为 50 Hz。重采样使用局部平移插值和局部旋转 SLERP，保留片段两个端点和原始时长。实际均匀采样率可能略偏离 50 Hz，保存在 `fps` 与 `timestamps` 中。

## 重定向

```bash
cd /data/zhangyu/code/Retarget/repos/GMR
MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/retarget_bones_q1_dataset.py \
  --input-dir /data/zhangyu/DATASET/bones-seed/soma_uniform/bvh \
  --output-dir /data/zhangyu/DATASET/bones-seed/q1_gmr \
  --workers 48 --fps 50 --iterations 6 --expected-clips 142220
```

首次导出会读取并编译 Q1 模型，每个 worker 复用同一份模型。输出保留源文件相对目录，避免同名片段相互覆盖。

相同命令可用于恢复。程序核对源文件、代码、参数、模型、依赖版本与导出文件的哈希，匹配时跳过已完成的片段。输出 NPZ 与 JSON 使用原子替换，失败片段在 JSON 与 catalog 中记录错误。

`--file-list` 可以指定内部使用的逐行 BVH 相对路径清单。`--limit` 与 `--max-frames` 用于短样本检查。

## Zike 后台任务

本次全量任务运行在 `tmux` 会话 `bones-q1-retarget`，回放服务运行在 `q1-bones-viewer`。

监督进程先处理当前已解压的源文件，解压完成后自动补扫新增片段，最后审计覆盖率并重试一次失败或缺失项。全量状态在 `/data/zhangyu/DATASET/bones-seed/.preparation/q1_retarget_supervisor_status.json`，日志在同目录 `q1_retarget_supervisor.log` 与 `q1_retarget_pass_*.log`。

输出目录的 `status.json` 对应当前批次，监督进程的状态包含整个语料的最终覆盖情况。

```bash
ssh Zike 'cat /data/zhangyu/DATASET/bones-seed/.preparation/q1_retarget_supervisor_status.json'
```

## 约束与质量记录

- URDF 关节角范围与每个输出帧间的关节速度限制。
- 每次 IK 迭代使用有限步长，浮动根节点的输出速度由源动作决定。
- 足底球与机器人碰撞盒约束在平坦地面以上。IK 后的精确几何检查若仍有穿地，会抬高根节点，并记录 `floor_correction_m`。
- 每帧保存有限值、关节范围、关节速度、足底与身体穿地、位置跟踪误差、地面修正检查。
- 默认合格阈值为关节范围误差 ≤ 1e-5 rad，关节速度 ≤ URDF 限制的 1.05 倍，足底及身体穿地 < 5 mm，目标点 RMSE < 8 cm，最终地面抬高修正 ≤ 3 cm。
- `source_support_estimate` 从人体足端高度与速度估计。JSON 中的足滑指标使用这些估计支撑帧。

这些检查覆盖运动学数据质量。动力学平衡、机器人自碰撞、力矩可行性和物体支撑仍需要后续检查。躺地、爬行、道具和杂技片段尤其需要结合回放筛选。

## 输出

每段输出一份 `.npz` 与一份 `.json`。主要数组包含 `root_pos`、`root_quat_wxyz`、`joint_pos`、`joint_vel`、`root_vel`、`body_pos`、`body_quat_wxyz`、`joint_names`、`body_names`、`timestamps`、`fps`、`source_positions` 和逐帧质量掩码。

四元数均为 wxyz。`root_vel` 使用 MuJoCo free-joint 切空间约定，前 3 维是线速度，后 3 维是角速度。原始人体骨架用于网页对照显示，具有自身的身高尺度。

目录中的 `catalog.jsonl` 供回放程序增量读取，`status.json` 记录进度、处理速度与预计剩余时间，`configuration.json` 保存本次实现、模型和参数指纹。

## 已完成的验证

- SOMA 源 FK 与独立参考实现比较，数值误差 < 1e-12。
- 检查额外 Root、混合平移通道、非法行数、NaN、重采样时长与四元数。
- 8 段完整动作导出共 3540 帧，覆盖走、跑、转向、跳跃、舞蹈、踢腿、爬行、起身。
- 在当前本地测试中，前六段逐帧质量检查通过，爬行及起身存在需要复查的帧。
- 同参数重跑验证 8 段均可恢复跳过。

回放操作见 [Q1 数据集 Viser 回放](q1_bones_replay.md)。
