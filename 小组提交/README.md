# 随机过程期末作业 · 次日光伏功率预测

[实验报告（PDF）](实验报告.pdf) · [第三题预测入口](第三题/solution.py)

| 题目 | 实验内容 | 运行入口 |
| --- | --- | --- |
| [第一题](第一题/) | 复现滚动预测，核算验证集和测试集误差 | [reproduce.py](第一题/reproduce.py) |
| [第二题](第二题/) | 比较四种方法，分析辐照变化、预测时距和典型误差 | [compare.py](第二题/compare.py) |
| [第三题](第三题/) | 比较历史残差校准与三状态模型，验证天气变化对预测的影响 | [run.py](第三题/run.py) |

## 运行环境

克隆完整仓库，在 `小组提交` 目录打开 PowerShell。以下命令按 Windows 11 编写。绘图使用微软雅黑。第一题使用 Python 3.13.11，第二、三题共用 Python 3.11.9。第三题可单独运行。

### 第一题

直接使用仓库中的 [工作流和原始数据](../packages/energy-expert/)，复现版本为 [pvod-reproduction-2026](https://github.com/TJ-Stochastic-PV/Wanxiang/tree/pvod-reproduction-2026)。若 StatsForecast 2.0.2 需要从源码编译，请安装 C++ 构建工具。

~~~powershell
py -3.13 -m venv .venv313
& ./.venv313/Scripts/python.exe -m pip install -r 第一题/requirements.txt
& ./.venv313/Scripts/python.exe 第一题/reproduce.py
~~~

脚本依次运行示例、滚动预测和误差核算。每个窗口预测 96 点，步长 96 点。逐点预测保存在 `第一题/raw`，汇总见 `第一题/metrics.csv`。

### 第二题

先运行第一题生成预测数据。以下前三行也用于单独运行第三题。

~~~powershell
py -3.11 -m venv .venv311
$python = (Resolve-Path ./.venv311/Scripts/python.exe).Path
& $python -m pip install -r 第三题/requirements.txt
& $python 第二题/compare.py
& $python 第二题/verify.py
~~~

第二题目录中，`scores.csv` 汇总四种方法的误差，`sensitivity.csv` 记录逐窗剔除结果，`case.csv` 保存误差最大的窗口。

### 第三题

使用上方 Python 3.11 环境。默认验证运行前两行即可，其余命令依次复现残差预实验、滚动评估、平移窗口检验和案例图。

~~~powershell
Push-Location 第三题
& $python run.py
& $python ablate.py
& $python evaluate.py
& $python window_check.py
& $python plot.py
Pop-Location
~~~

默认验证的三站平均 nMAE 为 1.1965%，前日同期为 2.4727%。滚动评估见 `第三题/results/summary.csv`。课程评测在第三题目录执行 `python run.py 输入目录 输出.csv`，输入目录包含 `history.csv` 与 `forecast.csv`。
