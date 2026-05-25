 乳腺肿瘤检测数据集 4000张 乳腺肿瘤 标注 voc yolo
label| pic_ _num| box_ _num
tumor :(4278，5468) .
total :(4279,5468)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8acf1296872d4fc18293effb2979f583.png)


使用YOLO（例如YOLOv5）进行训练
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5df564097d4247708fb0da0624fc5bbb.png)


使用YOLOv5对乳腺肿瘤检测数据集进行训练，指南，包括环境设置、数据准备、模型训练和评估等步骤。我们将详细描述每一步，并附上必要的代码示例。

### 1. 环境设置

首先，确保安装了YOLOv5所需的所有依赖项。

```bash
# 克隆YOLOv5仓库
git clone https://github.com/ultralytics/yolov5
cd yolov5

# 安装依赖
pip install -r requirements.txt
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/20404a243f814b669e40001fe503ee93.png)

### 2. 数据准备

同学，数据转换为YOLO格式。每个图像都需要一个对应的`.txt`文件，该文件包含边界框信息（类别ID和归一化后的坐标[x_center, y_center, width, height]）。同时，需要创建一个`data.yaml`文件来描述数据集的路径和类别信息。

假设你的目录结构如下：

```
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

#### 转换VOC标注到YOLO格式

如果你的数据是以VOC格式提供的，你需要编写脚本来将其转换为YOLO格式。

```python
import os
import xml.etree.ElementTree as ET
from pathlib import Path

def convert_voc_to_yolo(xml_files, output_dir):
    for xml_file in xml_files:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        size = root.find('size')
        w = int(size.find('width').text)
        h = int(size.find('height').text)

        output_path = os.path.join(output_dir, os.path.splitext(os.path.basename(xml_file))[0] + '.txt')
        with open(output_path, 'w') as f:
            for obj in root.iter('object'):
                difficult = obj.find('difficult').text
                cls = obj.find('name').text
                if cls not in ['tumor'] or int(difficult) == 1:
                    continue
                cls_id = 0  # Assuming only one class 'tumor'
                xmlbox = obj.find('bndbox')
                b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
                     float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
                bb = convert((w, h), b)
                f.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')

def convert(size, box):
    dw = 1./(size[0])
    dh = 1./(size[1])
    x = (box[0] + box[1])/2.0 - 1
    y = (box[2] + box[3])/2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x*dw
    w = w*dw
    y = y*dh
    h = h*dh
    return (x, y, w, h)

# 示例用法
xml_files = list(Path('path/to/voc/annotations').glob('*.xml'))
output_dir = 'path/to/yolo/labels/train'  # 或者 'val'
convert_voc_to_yolo(xml_files, output_dir)
```

#### 创建 `data.yaml`

```yaml
train: ./dataset/images/train/
val: ./dataset/images/val/

nc: 1  # 类别数量
names: ['tumor']  # 类别名称
```

### 3. 模型训练

使用YOLOv5进行训练。你可以根据需要选择不同的YOLOv5版本（如yolov5s、yolov5m等）。

```bash
python train.py --img 640 --batch 16 --epochs 50 --data path/to/data.yaml --weights yolov5s.pt
```

参数解释：
- `--img`: 输入图片尺寸。
- `--batch`: 批次大小。
- `--epochs`: 训练轮数。
- `--data`: 数据配置文件路径。
- `--weights`: 预训练权重路径。

### 4. 模型评估与推理

#### 评估

```bash
python val.py --weights runs/train/exp/weights/best.pt --data path/to/data.yaml --img 640
```

#### 推理

```bash
python detect.py --weights runs/train/exp/weights/best.pt --img 640 --conf 0.25 --source dataset/images/val/
```

这会输出检测结果到`runs/detect/exp`目录下。

### 5. 可视化界面（可选）

虽然YOLOv5自带了一些可视化工具，但如果你想构建一个更复杂的Web应用来展示预测结果，可以使用Streamlit。

```python
import streamlit as st
from PIL import Image
import torch

st.title("乳腺肿瘤检测系统")

@st.cache(allow_output_mutation=True)
def load_model():
    model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/exp/weights/best.pt')
    return model

model = load_model()

uploaded_file = st.file_uploader("上传一张图片...", type=["jpg", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    results = model(image)
    st.image(results.render(), caption='检测结果.', use_column_width=True)
```

从数据准备到模型训练、评估以及简单的可视化展示的全过程。请根据实际情况调整路径和参数。希望这些信息能帮助你成功地使用YOLOv5进行乳腺肿瘤检测任务。
