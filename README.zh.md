# 车牌识别

[English](README.md) · **简体中文**

一个可以在电脑或树莓派上运行的中国车牌识别流程：先用 YOLO 检测车牌位置，再把车牌摆正，最后用 PaddleOCR 识别字符。

## 工作流程

```text
输入图片 / 摄像头拍照
        │
        ▼
 1. 检测   YOLO（ultralytics）定位车牌边框
        │
        ▼
 2. 矫正   灰度化 + 二值化 + 霍夫直线 → 取角度中值 → 旋转摆正
        │
        ▼
 3. 识别   PaddleOCR 识别车牌文字
        │
        ▼
 在原图上绘制识别结果
```

| 模块 | 作用 |
| --- | --- |
| `license_plate_locate/LicensePlateDetector.py` | 加载 YOLO 权重，检测并裁剪车牌 |
| `license_plate_locate/LicensePlateAdjuster.py` | 用霍夫变换估计倾斜角并旋转车牌 |
| `license_plate_recognition_PaddleOCR/LicensePlateRecognizor.py` | 对矫正后的车牌运行 PaddleOCR |
| `license_plate_characters_segment/LicensePlateSegmenter.py` | 基于轮廓把车牌分割成 7 个字符（每个 24×44 像素），可替代整牌 OCR |
| `main.py` | 单张图片的命令行流程 |
| `UI.py` | Tkinter 图形界面：选择文件或用树莓派摄像头拍照，然后识别 |

## 项目结构

```text
.
├─ main.py                               # 单张图片识别流程
├─ UI.py                                 # Tkinter 图形界面（树莓派摄像头）
├─ license_plate_locate/                 # 检测 + 角度矫正
├─ license_plate_characters_segment/     # 字符分割
├─ license_plate_recognition_PaddleOCR/  # OCR 识别
└─ model/
   ├─ best.pt                            # YOLO 车牌检测权重
   └─ final_character_recognition_model.h5
```

## 快速开始

需要 Python 3.8 及以上版本。

```bash
pip install ultralytics opencv-python numpy paddlepaddle paddleocr pillow
```

### 命令行

打开 `main.py`，把 `model_path` 和 `input_image_path` 改成你自己的路径（例如 `model/best.pt`），然后运行：

```bash
python main.py
```

会弹出一个窗口，显示带车牌检测框和识别结果的图片。

### 树莓派图形界面

`UI.py` 通过 `picamera` 调用树莓派摄像头，所以需要在已启用摄像头的树莓派上运行：

```bash
pip install picamera
python UI.py
```

点击 **选择文件** 载入图片，或点击 **拍照** 拍一张照片，再点击 **识别车牌**。
