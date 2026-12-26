# Steady state under repeated excitation

稳态：重复激发后信号怎样稳定下来。本页是运行与核对说明。

每隔 TR 打一次相同射频，产生横向磁化并随后衰减，纵向磁化在间隔中恢复。TR 不够长，下一次激发前没回到平衡，后面的回波比第一次小。重复足够多次后，脉冲前的磁化和采集信号重复，达到稳态；一个 TR 内仍有翻转、衰减和恢复。

| 图 | 展示与读法 |
| --- | --- |
| [1：序列与磁化](demo_outputs/steady_state/steady_state_sequence_magnetization.png) | 前四次射频、TR、梯度和采集位置对齐。绿线看纵向恢复，橙线看各等色团横向幅度，蓝线看合信号，蓝点看采集值。扰相散开相位，合信号变小，单个等色团的横向磁化仍在。 |
| [2：重复激发](demo_outputs/steady_state/steady_state_repetitions.png) | 相同 60° 脉冲比较 TR 40/200 ms：短 TR 恢复更少、稳态信号更低。显示前 30 次，JSON 保留全部 80 次。 |
| [3：翻转角扫描](demo_outputs/steady_state/steady_state_flip_angle.png) | 1°–90°、间隔 1°，每角从平衡出发重复 320 次，取末 10 次均值；星号标出仿真最大值。角度太大也会消耗更多纵向磁化。 |

## 仿真设置

B0 = 3.0 T，水在共振上（0 Hz），f₀ = 127.728 MHz。PD 总和为 1，从平衡开始。T1 = 1000 ms、T2 = 80 ms 是教学值，**不是实测组织值**。无脑模体。

pypulseq 建立 200 µs 硬脉冲（相位均为 0）、预相位、读出和扰相梯度。TE = 6 ms，41 点读出、间隔 40 µs，第 21 点为梯度矩回到零的回波中心。64 个水等色团均匀分布在 16 cm，PD 各为 1/64；1 ms 扰相梯度产生 8 周期相位散开。

主线是**理想完全扰相梯度回波**：MRzero-Core `isochromat_sim(perfect_spoiling=True)` 在下一次激发前额外将横向分量置零。显式梯度后有少量残余，由理想重置清除；单靠一段梯度不保证完全扰相，也未建模实际 RF 扰相方案。其余设置与假设写入 JSON。

回波曲线全部来自 MRzero ADC；纵向磁化由相同 MRzero 算子记录，重建 ADC 与独立引擎核对。额外显示点插值累计梯度矩，不替代采集值。角度扫描批量运行独立点实验（B1 缩放及单位接收权重分别输出），不表示空间 B1 图或真实线圈阵列；在 60° 处与主线交叉核对。

## seed 42 的主要数值

幅度以平衡磁化为 1 归一化；“进入稳态”指此后所有回波都在末 10 次均值的相对 1% 内。

| TR | 第一次回波 | 60° 稳态信号 | 稳态脉冲前纵向磁化 | 进入 1% 范围 | 网格最优角 | 最优角稳态信号 |
| --- | --- | --- | --- | --- | --- | --- |
| 40 ms | 0.803449 | 0.060630 | 0.075462 | 第 11 次 | 16° | 0.131192 |
| 200 ms | 0.803449 | 0.246583 | 0.306906 | 第 8 次 | 35° | 0.292891 |

记录器 ADC 最大误差为 0；解析瞬态误差 < 3×10⁻⁷，纵向磁化误差 < 4×10⁻⁷。末 10 次在此次 CPU 精度下不再变化。曲线数据、版本、时序误差和判据见 [steady_state.json](demo_outputs/steady_state/steady_state.json)。

读图后再核对公式：`E1=exp(-TR/T1)`，`Mz_ss=(1-E1)/(1-E1*cos(alpha))`，`S_ss=Mz_ss*sin(alpha)*exp(-TE/T2)`。连续最优角（Ernst 角）`acos(E1)` 为 16.097875°/35.042062°；公式只作对照，未代替仿真出图。

## 运行与测试

Python >= 3.12，按 [README](../README.md#run) 在本地 `.venv` 安装固定版本与 pytest。PowerShell 在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe scripts/run_steady_state_demo.py --seed 42
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pytest tests/test_steady_state.py tests/test_teaching_demos.py tests/test_bloch_equation.py tests/test_epg_echo_train.py -q
```

输出在 `docs/demo_outputs/steady_state/`。中文需微软雅黑或 Noto Sans CJK/SC，缺少则报错；Ubuntu 安装 `fonts-noto-cjk`。三图已实际查看中文与标注，跨系统数值按测试容差核对。

入口与仓库内 skill 已在 EPG 后追加，文章 URL 留空；复核用 `--out` 保留已提交输出：

```powershell
.\.venv\Scripts\python.exe scripts/run_teaching_demos.py run steady_state --seed 42 --out output/steady_state_check
```

## 后续写作限制

这是教学仿真，不是临床工具、扫描测量或论文复现。未模拟 B0/B1 不均匀、层面轮廓、有限射频期间弛豫、噪声、流动、扩散或不扰相稳态。最佳角只针对给定条件的单次稳态幅度，不代表单位时间信噪比、图像质量或临床参数最优；单调下降也不能推广到任意相干序列或任意初始状态。
