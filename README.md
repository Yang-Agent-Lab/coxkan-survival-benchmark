# CoxKAN Survival Benchmark & Multi-Metric Evaluation Framework

临床生存分析可解释神经网络（CoxKAN）基线对照、可控高阶交互仿真与多维生存评测框架（公开模型骨架与评测套件）。

## 项目概览

针对临床生存建模中“排序指标高但概率校准差、风险函数形态不稳定”的常见问题，本仓库提供一套模块化的 Python / PyTorch 生存模型对照与评测骨架，覆盖经典生存基线（CoxPH、CoxNet、RSF）、深度与样条模型（MLP-Cox、SplineCox、CoxKAN）、可控非线性/纯交互仿真数据生成，以及 Uno C-index、综合 Brier 评分（IBS）、比例风险检验与函数形状稳定性评测模块。

### 核心模块

| 目录 / 文件 | 核心功能 |
| :--- | :--- |
| `src/models/` | 统一生存模型基类（`base.py`）与经典/可解释对照实现（`coxph.py`, `coxnet.py`, `rsf.py`, `mlpcox.py`, `splinecox.py`, `coxkan.py`） |
| `src/metrics/` | 多维生存评测套件：Uno C-index 与综合指标（`evaluate.py`）、概率校准与 IBS（`calibration.py`）、PH 假设诊断（`ph_diagnostics.py`）、风险函数形态稳定性（`shape_stability.py`） |
| `src/data/synthetic.py` | 可控非线性与高阶交互仿真生存数据生成器（支持主效应为零的纯交互基准测试） |

## 目录结构

```text
coxkan-survival-benchmark/
├── src/
│   ├── data/                 # 仿真生存数据生成器
│   ├── models/               # 生存模型基线与 CoxKAN 骨架
│   └── metrics/              # Uno C / IBS / PH 诊断 / 形状稳定性评测
├── LICENSE                   # MIT License
└── README.md
```

## 开源边界说明

- 本仓库公开通用的模型对照接口、可控仿真生成器与多维评测套件，便于复现与扩展临床生存分析实验。
- 为遵守在投论文规范与数据隐私要求，仓库**不包含未发表论文正文、内部实验结果表或任何私有临床患者数据**。
