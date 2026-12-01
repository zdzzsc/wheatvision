# 穗见 · 麦穗检测与计数

使用已经在 GWHD 数据集上训练的 YOLOv8s 权重，本地选择图片即可检测和计数，无需收集训练集或标注。

![穗见界面预览](docs/ui_detection.png)

## 启动

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在项目目录运行：

```powershell
uv sync
uv run wheat-counter
```

也可以双击 `start.bat`。依赖由 uv 和 `uv.lock` 管理；使用 CPU 版 PyTorch，不需要 CUDA。

## 使用

1. 选择图片或将图片拖进窗口，也可先使用 `examples/sample_wheat.png` 体验。
2. 点击「开始检测」。仓库已包含约 22.5 MB 的权重 `models/gwhd-yolov8s.pt`，安装依赖后可离线检测；权重缺失时会自动下载。
3. 在工作台查看绿色检测框及麦穗数量。滚轮缩放、拖动平移，双击恢复全图，悬停检测框可查看置信度。
4. 可切换原图与标注图，或调整阈值后重新检测。
5. 保存带编号与置信度的 PNG 原分辨率标注图，或导出带汇总计数及每个检测框坐标的 CSV。

CSV 使用 UTF-8 BOM，可用 Excel 打开。坐标单位为像素，原点位于自动校正 EXIF 方向后的图片左上角。即使没有检出麦穗，CSV 仍保留一条数量为 0 的汇总记录。

## 模型与效果

- [权重来源](https://huggingface.co/dronefreak/gwhd-yolov8s)，详细来源、许可及校验值见 [模型说明](models/README.md)。
- 模型类别：`wheat_head`，只检测麦穗，不判断病害或成熟度。
- 作者报告 GWHD 测试集 mAP@50 为 68.29%、召回率为 62.52%；这些不是对新图片的准确率保证。
- 使用 1024 像素推理尺寸、最多 1500 个检测框，保留原图坐标。特别密集、遮挡、远距离的图片可能漏检。平均置信度是已检出目标的平均分数，并不等于计数准确率。
- 权重页面标注 AGPL-3.0；训练数据署名及许可请参阅模型页面。
- 图片处理和推理均在本机完成，图片不会上传。安装依赖和权重缺失时的自动下载需要网络。

## 验证

```powershell
uv run python -m unittest discover -s tests -v
```

界面验收脚本会执行一次真实模型推理，并在 `outputs/` 生成界面截图、标注图与 CSV。使用仓库内的公开示例图片进行验证，无需再次下载照片：

```powershell
uv run python scripts/verify_app.py examples/sample_wheat.png
```

不指定图片时，脚本会尝试获取公开 GWHD 示例照片；也可传入自己的本地图片路径。示例图片来源及许可见 [示例说明](examples/README.md)。
