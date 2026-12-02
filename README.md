# ChemBench

GPU operator benchmarks for cuEquivariance, cuPotential and cuEST, together with
pinned application benchmarks from FastEq, FastPo and FastEST.

第一版将截图中的 **26 类算子**统一到同一目录、运行接口和结果格式。
目录登记、代码实现和 GPU 验证是不同状态；请结合 [覆盖清单](docs/coverage.md)
及 `reports/` 中的实际记录判断支持范围。NVIDIA ALCHEMI 暂不属于本版。

## 快速开始

Python 3.10+，基础安装只依赖 NumPy。GPU 库按领域分别安装，推荐使用三个隔离环境。

```bash
python -m pip install -e . pytest
python -m chembench list
python -m pytest tests -q

# 在安装了相应 NVIDIA 库的 Linux/CUDA 环境中运行
python -m chembench run --config configs/equivariance-smoke.json --output results/equivariance.json
python -m chembench run --config configs/potential-smoke.json --output results/potential.json
python -m chembench run --config configs/est-smoke.json --output results/est.json

# 选择单个算子；命令行选项覆盖配置文件
python -m chembench run --suite est --operators multipole nabla --size 1 --dtype float64
```

环境、依赖和验证说明见 [environment.md](docs/environment.md)。
GPU 编号由 `--device cuda:N` 指定，也可以先设置 `CUDA_VISIBLE_DEVICES` 后使用 `cuda:0`。
`size` 分别表示等变特征批大小、势函数 interaction/particle 数量、电子结构水分子数量。

## 结果与计时口径

每个算子在独立进程运行，默认 300 秒超时，输出 JSON 和同名 CSV。
JSON 保存原始计时样本、预热次数、数值误差、配置、实际后端、包版本和时间。
构建、参考计算与显式 snapshot 不进入计时；计时前后同步 GPU。
这是同步主机调用延迟，不是纯 CUDA event kernel 时间。
OpenMM getState 自带下载，部分 cuEST wrapper 的 workspace 分配仍在调用时间内。

状态包括 passed、numerical_failure、unavailable、unsupported、error、timeout。
默认任何非 passed 状态使命令失败。`--allow-incomplete` 仅允许缺失依赖或不支持接口，
数值失败、异常和超时仍使命令失败。

不以 hcore 代替 Kinetic/Potential，不以总 SCF 梯度代替 Nabla，
不以整个 PME 时间代替 Spread/Convolve/Interpolate 独立时间。
对于 opaque 输出的 cuPotential 阶段，独立计时该阶段，在计时外运行下游流程验证数值，
并标记其验证范围。详情见各适配器文档。

## 原应用 benchmark

通过 [sources.lock.json](chembench/sources.lock.json) 固定来源提交，按需获取上游。
不复制模型权重、历史结果或许可证未明确的代码。独立算子测试无需获取上游。

```bash
python -m chembench fetch fastpo
python -m chembench fetch fastest
python -m chembench fetch fasteq

# application 自身选项放在项目名之前；-- 后完整转交上游
python -m chembench application --python /path/to/cupo/python fastpo -- --help
python -m chembench application --python /path/to/cuest/python fastest -- --config configs/suites/extended.json --gpu 0 --out results/extended
```

FastPo 保留四场景 NPT、规模扩展和 profiling；FastEST 保留 HF/PBE0、PCM/ECP、
应用梯度和密度重放。FastEq 原 MACE 入口依赖上游缺失的 `_operator_sweep.py`，
launcher 会明确报错，对应四类算子可用本仓库独立适配器运行。
详见 [上游整合说明](docs/upstream.md)。

## 布局

```text
chembench/catalog.py           26 类算子清单与惰性导入
chembench/runner.py            同步计时、两次数值检查、资源清理
chembench/worker.py            独立进程与超时
chembench/adapters/            真实后端与参考实现
chembench/application.py       上游版本锁定与应用入口
configs/                      三领域 smoke 配置
tests/                        CPU 契约测试与可选 GPU 测试
reports/                      实际验证结果及局限
docs/                         环境、覆盖清单、方法与来源
```
