# 随机过程期末作业　次日光伏功率预测

小组组织 [TJ-Stochastic-PV](https://github.com/TJ-Stochastic-PV) · [Wanxiang 项目仓库](https://github.com/TJ-Stochastic-PV/Wanxiang) · [路线 B 版本](https://github.com/TJ-Stochastic-PV/Wanxiang/tree/pvod-reproduction-2026)

实验报告见 [PDF](实验报告.pdf) 和 [Markdown](实验报告.md)。第三题最终评测文件为 [q3/solution.py](q3/solution.py)。所有命令从本文件所在目录开始，在 Windows PowerShell 中执行。各题采用独立环境。

## 第一题

A 组员运行环境为 Windows 11 x64、CPython 3.13.11。原项目提交 065315cc5542dcdc6963332a47c5f21e691dbae8。A交付/q1/vendor 保留项目子集、许可证与 dataset/PVOD/station00.csv。完整依赖见 A交付/requirements.txt。安装 StatsForecast 2.0.2 时若无适用的二进制包，需 C++ 构建工具。

~~~powershell
python -m venv .venvA
& ./.venvA/Scripts/python.exe -m pip install -r A交付/requirements.txt
& ./.venvA/Scripts/python.exe A交付/q1/reproduce.py
~~~

脚本配置 PYTHONPATH，固定 PYTHONHASHSEED=0 和单线程，搜索种子 0、抽图种子 42。执行 quickstart 和 pvod_models_pipeline，参数为 --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot --output raw。重跑会刷新原始记录。可直接使用下方的独立核算命令检查已附预测。原始日志见 A交付/q1/run.log，选型见 raw/selection.json，验证与测试汇总见 metrics.csv。

## 第二题与第三题预实验

B 原实验环境为 Python 3.13.5，版本见 B部分/requirements.txt。下方核算和分析也在 Python 3.11.9、NumPy 2.4.6、pandas 3.0.3、Matplotlib 3.11.0 下通过。使用中文字体微软雅黑。选用 Python 3.11.9 时从提交目录执行以下命令。

~~~powershell
python -m venv .venvC
$pvPython = (Resolve-Path ./.venvC/Scripts/python.exe).Path
& $pvPython -m pip install -r q3/requirements.txt
& $pvPython A交付/q1/audit.py
& $pvPython A交付/q2/run_q2.py
& $pvPython B部分/q2/compare.py
& $pvPython A交付/q3_extra/preexperiment.py
& $pvPython A交付/q3_extra/quarters.py
& $pvPython B部分/q3/ablate.py
& $pvPython B部分/q2/verify.py
~~~

A交付/q2 是三法时距比较。报告采用 B部分/q2 的四法比较和四法平均误差最大窗口，见 scores.csv、windows.csv、sensitivity.csv 和 case.csv。A交付/q3_extra 与 B部分/q3 为残差预实验，读取 q3/baseline.py 和 q3/train.csv，四季对照见 B部分/q3/summary.csv。第二、三题均为确定性计算。

## 第三题正式方法

延用上面的 Python 3.11.9 环境。原始 run.py 从工作目录加载 train.csv，先进入 q3。

~~~powershell
Push-Location q3
& $pvPython run.py
& $pvPython evaluate.py
& $pvPython window_check.py
& $pvPython plot.py
Pop-Location
~~~

默认自测结果为 SeasonalNaive 2.4727%、solution 1.1965%。教师文件接口为在 q3 目录执行 python run.py 输入目录 输出.csv，输入目录含 history.csv 与 forecast.csv。评分仅依赖 NumPy 和 pandas。baseline.py 保留课程原版，previous.py 用于旧版对照。results/summary.csv 和 sites.csv 为分时段和分站 nMAE（%），daily.csv 各列均值对应 915 个场站日汇总。lower 与 upper 为阈值 0.180、0.190 的敏感性实验。fixed_model_days.csv 为 354 个去重样本，windows.csv 为 30 组平移窗口。预测记录 predictions.csv.gz 的单位为 MW。
