# Spin echoes and gradient echoes: T2 and T2*

自旋回波和梯度回波：T2 和 T2*。这是给「从序列到定量图」准备的教学演示说明，文章尚未发布，入口 URL 留空。

先看三张图，再核对符号和数字：

1. [序列与合磁化](demo_outputs/spin_echo_t2_t2star/spin_echo_t2_t2star_sequence_magnetization.png)：每列的射频、梯度、采集和磁化共用时间轴。左列的实际梯度回波在 TE 消去位置相位，静态频差仍使蓝色回波变小；右列 180° 后相位逐渐收回，绿色回波回到灰色无分散控制的 T2 包络上。**两列只在回波中心比较幅度，不把整个波形形状当作唯一变量对照。**
2. [相位散开与收回](demo_outputs/spin_echo_t2_t2star/spin_echo_t2_t2star_phase_refocusing.png)：从同一批等色团中取 x=0、9 个频率作为彩色示例，颜色始终跟着同一个自旋。180° 前后方向作上下镜像，之后频率快慢保持不变，到 TE 才同相。粗箭头来自该位置全部频率的加权合磁化；9 个示例不能当成等权频率分布。箭头长度随 T2 变短，未被 180° 恢复。
3. [多个 TE 的回波幅度](demo_outputs/spin_echo_t2_t2star/spin_echo_t2_t2star_echo_amplitudes.png)：控制组两组顶点重合；打开静态频率分散后，GRE 跟着 T2*，SE 各次回波中心跟着 T2。各点是**从平衡态重新激发的独立实验**，不是 CPMG 回波链。实线连接仿真点，虚线是连续分布解析核对；取样位置为设计回波中心，未把衰减引起的微小波峰偏移用于拟合。

## 模型和核对方法

pypulseq 建立序列，经 `pulseq_rs` 导入，由 MRzero-Core `isochromat_sim` 产生图一和图三的 ADC。图二直接记录 MRzero 的旋转、弛豫、频差进动算子。实际 `.seq` 通过时序检查，RF 在导入的中心作理想瞬时旋转：90° 绕 y，180° 绕 x。有限 RF 的离共振效应未模拟，不能用 200 μs 脉冲的实际带宽为本例截断频宽背书。

同一批 36,009 个加权等色团：4 mm 范围内 9 个位置 × 4,001 个频率，PD 总和为 1。每个自旋的频率在整次实验中不变，位置与频率独立。教学值 T1=1 s、T2=80 ms、B1=1，并非实测组织参数。无频率分散控制保留所有位置、PD、T1、T2、B1 和序列，只将显式 B0（单位 Hz）设为零。GRE 的位置梯度矩在 TE 为零；SE 不加空间梯度，靠 180° 重聚静态频差。在回波中心两者都没有位置失相，本篇不再讲怎样把回波放进采集窗。

全部预期频率分散由显式 B0 给出：MRzero 内部 `T2dash=∞`、每个自定义点的 `spin_count=1`，并用 `nyquist=∞` 关闭额外随机位置偏移，避免叠加第二份失相。MRzero 正频偏按 `exp(-i 2π f t)` 顺时针进动；复数 ADC 核对包含导入器的接收相位旋转，图二画的是横向磁化本身。

连续洛伦兹型分布的半高半宽 h=4 Hz（全宽 8 Hz）：

```text
p(f) = h / [π (f² + h²)]                     f、h 的单位为 Hz
∫ p(f) exp(-i 2π f t) df = exp(-2π h |t|)
1/T2′ = 2π h
1/T2* = 1/T2 + 1/T2′
GRE(TE) = exp(-TE/T2*)
SE(TE)  = exp(-TE/T2)
```

故本例连续模型 T2′=39.788736 ms，T2*=26.572606 ms。SE 在 180° 之后的频差相位有效时间为 `t-TE`，到 TE 为零；T2 仍按真实经过时间衰减。这个指数关系限定于此洛伦兹型模型；频率分布形状会改变失相包络，不能声称任意静态 B0 分布都有同一个单指数 T2*。相关理论背景可参见 [可逆与不可逆横向弛豫的技术综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC4163152/)，本演示不是该论文的复现。

实际求和使用 −2000 到 +2000 Hz、步长 1 Hz 的对称网格，梯形权重截断后重新归一化，未随机抽取洛伦兹长尾。截掉的连续尾部概率约 0.1273%。在 0–160 ms 内，有限求和对连续特征函数的最大绝对误差为 0.00122812；扩大至 ±4000 Hz、步长 0.5 Hz 后为 0.000621526。默认频率网格的周期为 1 s，因此不把结果外推到长时间。误差和加密核对直接保存到 [JSON](demo_outputs/spin_echo_t2_t2star/spin_echo_t2_t2star.json)。

## Seed 42 的主要数字

TE 为 10、20、40、60、80、100、120 ms；对 `log(回波幅度)` 作带自由截距的线性拟合，不加入噪声或拟合权重。

| 条件 | GRE 拟合衰减时间 / ms | SE 拟合衰减时间 / ms | TE=60 ms 的 GRE 幅度 | TE=60 ms 的 SE 幅度 |
| --- | --- | --- | --- | --- |
| 无频率分散 | 80.000007 | 80.000005 | 0.472366 | 0.472366 |
| 静态洛伦兹型频率分散 | 26.572612 | 79.999998 | 0.104696 | 0.472366 |

连续分布在 TE=60 ms 预测 GRE=0.104563、SE=0.472367。GRE 的小差异来自有限频率网格与截断归一化，不隐藏为浮点误差；拟合 T2* 与连续值相差约 0.000022%。所有 ADC 对独立有限等色团复数求和的最大绝对误差 <10⁻⁵，回波时间误差 <3 ns；GRE 中心残余位置梯度矩 <2.3×10⁻⁴ m⁻¹。全精度曲线、相位、权重、版本和检查数在 JSON 中，图上只保留读图必需的数字。

## 复现与测试

仓库内 Python >=3.12 的 `.venv`，按 [README](../README.md#run) 先装 CPU torch，再装固定依赖及 pytest；不使用全局 Python 环境。需要中文字体，Windows 使用 Microsoft YaHei，Linux 可用 Noto Sans CJK/SC；缺字体会给出明确错误，不丢弃中文标注。

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe scripts/run_spin_echo_t2_t2star_demo.py --seed 42
.\.venv\Scripts\python.exe scripts/run_teaching_demos.py run spin_echo_t2_t2star --seed 42 --out output/spin_echo_t2_t2star_check
.\.venv\Scripts\python.exe -m pytest tests/test_spin_echo_t2_t2star.py tests/test_teaching_demos.py -q
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

默认输出仅在新的 `docs/demo_outputs/spin_echo_t2_t2star/`：三张 PNG 和一个 JSON。复核请传 `--out`。教学入口在 `steady_state` 之后追加；skill 和目录记录保留在仓库的 `.cursor/skills/teaching-demos/` 内。

本机验证：新演示及教学入口共 40 项通过；全量为 150 项通过、4 项失败。失败均为旧输出的数值对照（`brain_kspace_artifacts`、`encoding_3d`、`phase_encoding`、`same_spins`），已将原始基线 `ff67fc2` 导出到检出内忽略目录，用同一 `.venv` 复现四项相同失败；旧代码、旧输出和对应测试保持原样。

## 写文章时的边界

这是教学仿真，不是临床工具、扫描测量或论文复现，也没有生成或验证定量图。T1、T2、频宽、空间分布均为教学设定。结论依赖静止自旋的恒定频率和理想宽带 180°，没有有限脉冲离共振、B1 误差、层面轮廓、扩散、运动、交换、随时间变化的场或噪声。180° 只重新聚焦本例可逆的静态失相，不能逆转 T2；也不能据此声称实际扫描总能完全消除磁敏感效应、测得无偏 T2/T2*，或改善到某种临床精度。无噪声拟合接近设定值不代表测量准确度。
