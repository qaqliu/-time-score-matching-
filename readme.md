# 基于概率路径的密度比估计方法的研究及初步探索

> 本科毕业设计 · 配套代码仓库

基于 [dre-prob-paths](https://github.com/ksnxr/dre-prob-paths) 重构与编写。通过连续时间分数匹配（Continuous Time Score Matching）及其变体，研究不同概率路径下的密度比估计与互信息估计问题。

## 实验概览

本项目涵盖三类实验，每类均支持 CTSM、CTSM-v、DRE-inf 三种损失函数：

| 实验 | 数据集 | 概率路径 | 核心问题 |
|------|--------|---------|---------|
| **Gaussians** | $p=\mathcal{N}(0,I)$, $q=\mathcal{N}(4,I)$ | OneVP（方差保持） | 密度比估计 |
| **GMMs** | $p$ 和 $q$ 均为 2 分量高斯混合模型 | TwoSB（Schrödinger Bridge） | 密度比估计 |
| **MIs** | 块对角协方差相关高斯 | OneVP（方差保持） | 互信息估计 |

### 三种损失函数

- **CTSM** (`ctsm`): 条件时间分数匹配，预测标量 epsilon target，通过目标方差加权
- **CTSM-v** (`ctsmv`): CTSM 的逐维度参数化版本，对每个维度独立预测 epsilon target，收敛方差更小
- **DRE-inf** (`dre_inf`): 基于时间分数匹配（TSM）的连续时间损失，包含路径方差权重和边界项

### 评估方式

训练得到的模型输出时间分数 $s_\theta(x, t)$，通过 ODE（RK45）从 $t \approx 0$ 积分到 $t \approx 1$，恢复对数密度比 $\log r(x) = \log \frac{q(x)}{p(x)}$。对 Gaussians/GMMs 计算估计值与真实 log-ratio 之间的 MSE；对 MIs 将恢复的 log-ratio 在 $q(x)$ 下求期望，得到互信息估计值并与真实 MI 比较。

## 目录结构

```
├── main.py                  # CLI 入口，解析参数并动态加载配置
├── configs/                 # 实验配置（ml_collections），按 实验/loss/维度 组织
├── pipeline/                # 训练 & 评估主循环
│   ├── run_gaussians.py     #   Gaussians 实验
│   ├── run_gmms.py          #   GMMs 实验
│   └── run_MIs.py           #   MIs 实验
├── datasets/                # 数据集定义（@register 注册系统）
│   └── toy_datasets.py
├── models/                  # 神经网络模型（MLP / 参数化矩阵网络）
│   └── toy_models.py
├── losses/                  # 损失函数工厂
│   ├── ctsm.py              #   make_ctsm_loss / _sb_loss / _MI_loss
│   ├── ctsmv.py             #   make_ctsmv_loss / _sb_loss / _MI_loss
│   └── dre-inf.py           #   make_tsm_loss / _sb_loss / _MI_loss
├── prob_paths/              # 概率路径（边标分布 & epsilon target）
│   └── toy_prob_paths.py    #   OneVP, TwoSB
├── utils/                   # 工具（Timer 等）
├── script/                  # Bash 批量运行脚本
├── results/                 # 实验结果 JSON（loss / MSE / 耗时等）
└── model_chkpt/             # 模型检查点
```

### 可用的超参数维度

| 实验 | 维度 |
|------|------|
| Gaussians | 2, 5, 10, 15, 20 |
| GMMs | 2 |
| MIs | 40, 80, 160, 320 |

## 环境配置

```bash
conda create -n my-dre python=3.10.15 -y
conda activate my-dre
pip install -r my_requirements.txt
```

核心依赖：PyTorch 2.3, scipy, ml_collections, transformers（仅用于 cosine scheduler）

## 使用方式

### 单个实验

```bash
python main.py --experiment_type Gaussians --loss_type ctsmv --dim 20
```

参数说明：

| 参数 | 可选值 | 说明 |
|------|-------|------|
| `--experiment_type` | `Gaussians`, `GMMs`, `MIs` | 实验类型 |
| `--loss_type` | `ctsm`, `ctsmv`, `dre_inf` | 损失函数 |
| `--dim` | 视实验而定 | 数据维度 |

### 批量运行

```bash
bash script/run_gaussians.bash   # 全部 Gaussians 实验（3 loss × 5 dim = 15 组）
bash script/run_gmms.bash        # 全部 GMMs 实验（3 loss × 1 dim = 3 组）
bash script/run_mis.bash         # 全部 MIs 实验（3 loss × 4 dim = 12 组）
```

### 结果格式

训练完成后在 `results/{实验类型}/{loss}/dim{dim}d.json` 输出 JSON：

```json
{
  "loss": [[step0, loss0], [step1, loss1], ...],
  "mse":  [[step0, mse0],  [step1, mse1],  ...],
  "total_time": 56.98
}
```

MIs 实验额外包含 `"estimated_mi"` 字段。模型检查点同时保存至 `model_chkpt/`。

## 关键设计

- **注册系统**: `datasets`、`models`、`prob_paths` 均通过 `@register` 装饰器注册，`get_*()` 按名称动态获取，便于通过配置文件切换组件
- **配置驱动**: 所有超参数集中在 `configs/` 下，每个 (实验, loss, 维度) 组合独立一个文件
- **损失闭包**: 每个损失模块导出 `make_*_loss()` 高阶函数，返回 `step_loss(model, samples)` 闭包，内部封装路径概率、时间采样与目标计算
