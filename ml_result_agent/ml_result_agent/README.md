# 机器学习实验结果分析 Agent

这是一个本地可运行的机器学习实验结果分析 Agent，用于读取实验结果 CSV，自动生成指标汇总表、排名表、最优方法表、图表和 Markdown 实验分析报告。

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

也可以直接安装：

```bash
pip install pandas matplotlib
```

## 2. 生成示例数据

```bash
python ml_result_agent.py --create-demo
```

运行后会生成：

```text
results.csv
```

## 3. 运行分析 Agent

```bash
python ml_result_agent.py --input results.csv --output outputs
```

## 4. 输出结果

运行后会在 `outputs` 文件夹中生成：

```text
outputs/
├── summary_table.csv
├── ranking_table.csv
├── best_method_table.csv
├── analysis_report.md
└── figures/
    ├── MNIST_test_acc_bar.png
    ├── MNIST_mia_attack_acc_bar.png
    ├── MNIST_train_time_bar.png
    └── ...
```

其中 `analysis_report.md` 是自动生成的实验分析报告，可以复制到论文或实验报告中。

## 5. CSV 格式要求

推荐格式如下：

```csv
dataset,method,test_acc,mia_attack_acc,train_time
MNIST,Baseline,0.9821,0.7112,32.5
MNIST,Hu-DMIG,0.9758,0.6234,45.2
MNIST,DMIG+,0.9804,0.5817,51.8
```

字段说明：

- `dataset`：数据集名称
- `method`：方法或模型名称
- `test_acc`：测试准确率，越高越好
- `mia_attack_acc`：成员推理攻击成功率，越低越好
- `train_time`：训练时间，越低越好

## 6. 自定义列名

如果你的 CSV 中不是 `dataset` 和 `method`，可以手动指定：

```bash
python ml_result_agent.py --input your_results.csv --output outputs --dataset-col 数据集 --method-col 方法
```
