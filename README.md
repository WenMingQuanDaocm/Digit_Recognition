# 实验二：手写数字识别

本项目为人工智能实验二的手写数字识别实验。实验使用 MNIST 手写数字数据集，比较 K 近邻模型（KNN）和多层感知机模型（MLP）在数字识别任务上的分类效果，并将实验结果保存到 `results` 目录中。

## 项目结构

```text
work2/
|-- data/                    # MNIST 数据缓存目录
|-- results/                 # 实验结果输出目录
|   |-- final_result.txt     # KNN 和 MLP 的最佳结果
|   |-- knn_results.csv      # KNN 不同 k 值的实验结果
|   |-- mlp_class_f1.csv     # 最佳 MLP 对数字 0-9 的 F1 分数
|   `-- mlp_results.csv      # MLP 不同隐藏层结构的实验结果
|-- src/
|   `-- digit_recognition.py # 主程序
|-- requirements.txt         # Python 依赖
`-- README.md
```

## 实验内容

实验使用 `sklearn.datasets.fetch_openml` 加载 MNIST 数据集：

- 数据集名称：`mnist_784`
- 数据集版本：`version=1`
- 图像大小：`28 x 28 = 784` 个像素
- 数字类别：`0-9`

数据预处理与划分方式：

- 将像素值除以 `255.0`，归一化到 `[0, 1]`
- 将标签转换为 `int` 类型
- 使用 `np.random.RandomState(42)` 随机选取 10000 个样本
- 使用 `train_test_split` 按 `80% / 20%` 划分训练集和测试集
- 使用 `stratify=y` 保证类别比例一致

## 模型设置

KNN 模型搜索以下邻居数：

```python
n_neighbors = [1, 3, 5, 7, 9]
```

MLP 模型搜索以下隐藏层结构：

```python
hidden_layer_sizes = [(50,), (100,), (100, 50), (200, 100)]
```

MLP 固定参数：

```python
activation = "relu"
max_iter = 50
batch_size = 128
early_stopping = True
random_state = 42
```

评价指标包括：

- Accuracy
- Macro-F1

## 环境配置

建议在项目根目录 `work2` 下使用虚拟环境运行。

创建并激活虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

安装依赖：

```powershell
pip install -r requirements.txt
```

如果 PowerShell 不允许执行激活脚本，也可以直接使用虚拟环境中的 Python：

```powershell
.\.venv\Scripts\python.exe src\digit_recognition.py
```

## 运行方法

在项目根目录运行：

```powershell
python src\digit_recognition.py
```

首次运行时，程序会从 OpenML 下载 MNIST 数据集并缓存到 `data` 目录，因此需要网络连接。运行成功后会输出：

```text
Results saved to results/
```

## 实验结果

当前一次运行得到的最佳结果如下：

```text
Best KNN Model
n_neighbors: 1
Accuracy: 0.949500
Macro-F1: 0.949347

Best MLP Model
hidden_layer_sizes: (200, 100)
Accuracy: 0.949500
Macro-F1: 0.949104
```

KNN 的完整结果保存在：

```text
results/knn_results.csv
```

MLP 的完整结果保存在：

```text
results/mlp_results.csv
```

最佳 MLP 模型对数字 `0-9` 的各类别 F1 分数保存在：

```text
results/mlp_class_f1.csv
```

## 说明

本项目保持实验文档中的基本实验思路，主要完成了数据加载、预处理、模型训练、超参数搜索、模型评价和结果保存等必要代码。主程序可直接通过以下命令运行：

```powershell
python src\digit_recognition.py
```
