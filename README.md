# CrackScope 裂缝分割与量测系统

基于轻量 U-Net、OpenCV 和 Tkinter 的桌面图像分析工具。可切换网络与形态学黑帽算法，查看响应图、二值掩膜和中心骨架，估算长度、宽度、面积，并批量导出结果。

## 本地运行

使用带 Tkinter 的 Python 3.12。在仓库目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python main.py
```

仓库附带训练好的 crack.onnx 和验证集选出的 settings.json。启动后点击“打开图像”，选择宽和高均为 32 至 2048 像素的图片。无需下载数据集即可分析本地照片。没有标注的图片不显示 F1 与 IoU。标尺为 0 时按像素统计，输入可靠的毫米/像素比例后可换算长度和面积。量测结果仅适用于教学研究。

## 数据准备与复现

[DeepCrack 原始仓库](https://github.com/yhlleo/DeepCrack/tree/8202a60701068645c883ed68b95fd3f30914d90c) 中的图像和标注仅供非商业研究和教学使用。本仓库未重新分发数据。将作者提供的 dataset/DeepCrack.zip 解压，使 train_img、train_lab、test_img、test_lab 四个目录与 main.py 同级。

使用随附模型复算并生成八组内置示例，依次运行以下命令。评估会重写 settings.json 和输出目录。

```bash
python dataset.py
python evaluate.py
python measure.py
python selftest.py
```

重新启动 main.py 可查看标注和误差图。如需从零训练，请在运行 dataset.py 后、evaluate.py 前执行以下命令。训练会覆盖模型，请在副本中操作。

```bash
python -m pip install -r train_requirements.txt
python train.py
```

## 实验结果

使用 257 张图训练、43 张图验证、237 张原始测试图评估。下表为汇总所有测试像素后的指标。

|方法|精确率|召回率|F1|IoU|
|---|---:|---:|---:|---:|
|黑帽法|0.741|0.475|0.579|0.407|
|轻量 U-Net 与面积筛选|0.862|0.802|0.831|0.711|

细小分支可能被面积筛选删除。较高的分割 F1 不能保证长度估计准确。

## 数据引用

Liu Y, Yao J, Lu X, Xie R, Li L. DeepCrack: A deep hierarchical feature learning architecture for crack segmentation. Neurocomputing, 2019, 338, 139–153. [DOI](https://doi.org/10.1016/j.neucom.2019.01.036).
