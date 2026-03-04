## 1. 生成量化数据集（这一步建议使用50-100张图，会提高量化精度）

**使用yolov5_obb_convert_rknn**

需要把第一步得到的onnx和json文件拷到yolov5_obb_convert_rknn目录下

```bash
python gen_dataset.py
```

---

### 2. 模型转换+python推理（电脑仿真）
```bash
python convert.py
```

会得到仿真测试图result.jpg和rknn模型
