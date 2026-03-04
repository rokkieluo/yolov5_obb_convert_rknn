import cv2
import numpy as np
import json
from rknn.api import RKNN
import os
import sys

# ONNX模型路径
ONNX_MODEL = "yolov5s-obb.onnx"
# 输出RKNN模型路径
RKNN_MODEL = "yolov5s-obb.rknn"
# 量化参数选择
QUANTIZE_ON = True
# 量化校准数据集位置
DATASET = "./dataset.txt"
# 测试图片路径
IMA_PATH = "./img/P0032.png"
# json路径
JSON_PATH = "./yolov5s-obb.json"
# 输入大小（根据实际模型训练时的输入来）
IMG_SIZE = 640
# 置信度
OBJ_THRESH = 0.2
# nms阈值
NMS_THRESH = 0.4


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    """
    Resize and pad image while meeting stride-multiple constraints
    Returns:
        im (array): (height, width, 3)
        ratio (array): [w_ratio, h_ratio]
        (dw, dh) (array): [w_padding h_padding]
    """
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int): # [h_rect, w_rect]
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # wh ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r)) # w h 
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0]) # [w h]
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # [w_ratio, h_ratio]

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, ratio, (dw, dh)

def scale_polys(img1_shape, polys, img0_shape, ratio_pad=None):
    # ratio_pad: [(h_raw, w_raw), (hw_ratios, wh_paddings)]
    # Rescale coords (xyxyxyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = resized / raw
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0] # h_ratios
        pad = ratio_pad[1] # wh_paddings

    polys[:, [0, 2, 4, 6]] -= pad[0]  # x padding
    polys[:, [1, 3, 5, 7]] -= pad[1]  # y padding
    polys[:, :8] /= gain # Rescale poly shape to img0_shape
    #clip_polys(polys, img0_shape)
    return polys

def rbox2poly(obboxes):
    """
    Trans rbox format to poly format.
    Args:
        rboxes (array/tensor): (num_gts, [cx cy l s θ]) θ∈[-pi/2, pi/2)

    Returns:
        polys (array/tensor): (num_gts, [x1 y1 x2 y2 x3 y3 x4 y4]) 
    """

    center, w, h, theta = np.split(obboxes, (2, 3, 4), axis=-1)
    Cos, Sin = np.cos(theta), np.sin(theta)

    vector1 = np.concatenate(
        [w/2 * Cos, -w/2 * Sin], axis=-1)
    vector2 = np.concatenate(
        [-h/2 * Sin, -h/2 * Cos], axis=-1)

    point1 = center + vector1 + vector2
    point2 = center + vector1 - vector2
    point3 = center - vector1 - vector2
    point4 = center - vector1 + vector2
    order = obboxes.shape[:-1]
    return np.concatenate(
        [point1, point2, point3, point4], axis=-1).reshape(*order, 8)


def preprocess(img, img_size, stride=32):
    img_lb, ratio, pad = letterbox(img, img_size, stride=stride, auto=False)
    img_lb = img_lb[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    img_lb = np.ascontiguousarray(img_lb, dtype=np.float32)
    return img_lb[None], ratio, pad


def make_grid(nx, ny):
    xv, yv = np.meshgrid(np.arange(nx), np.arange(ny))
    return np.stack((xv, yv), 2).reshape(1, 1, ny, nx, 2).astype(np.float32)


def decode_heads(raw_outputs, anchors, strides):
    decoded = []
    for i, out in enumerate(raw_outputs):
        # out: (1, na*no, h, w)
        bs, ch, ny, nx = out.shape
        na = anchors[i].shape[0]
        no = ch // na
        out = out.reshape(bs, na, no, ny, nx).transpose(0, 1, 3, 4, 2)
        y = 1 / (1 + np.exp(-out))

        grid = make_grid(nx, ny)
        anchor_grid = anchors[i].reshape(1, na, 1, 1, 2) * strides[i]

        y[..., 0:2] = (y[..., 0:2] * 2 - 0.5 + grid) * strides[i]
        y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * anchor_grid
        decoded.append(y.reshape(bs, -1, no))
    return np.concatenate(decoded, axis=1)


def nms_obb_np(pred, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False, multi_label=True, max_det=1500):
    nc = pred.shape[2] - 5 - 180
    class_index = 5 + nc
    x = pred[0]

    xc = x[:, 4] > conf_thres
    x = x[xc]
    if x.shape[0] == 0:
        return np.zeros((0, 7), dtype=np.float32)

    x[:, 5:class_index] *= x[:, 4:5]
    theta_idx = np.argmax(x[:, class_index:], axis=1)
    theta = (theta_idx - 90) / 180.0 * np.pi

    if multi_label:
        i, j = np.where(x[:, 5:class_index] > conf_thres)
        if i.size == 0:
            return np.zeros((0, 7), dtype=np.float32)
        conf = x[i, j + 5]
        cls = j.astype(np.float32)
        dets = np.stack([x[i, 0], x[i, 1], x[i, 2], x[i, 3], theta[i], conf, cls], axis=1)
    else:
        conf = x[:, 5:class_index].max(1)
        j = x[:, 5:class_index].argmax(1)
        mask = conf > conf_thres
        dets = np.stack([x[:, 0], x[:, 1], x[:, 2], x[:, 3], theta, conf, j.astype(np.float32)], axis=1)
        dets = dets[mask]

    if dets.shape[0] == 0:
        return np.zeros((0, 7), dtype=np.float32)

    if classes is not None:
        dets = dets[np.isin(dets[:, 6], np.array(classes, dtype=np.float32))]

    if dets.shape[0] == 0:
        return np.zeros((0, 7), dtype=np.float32)

    kept = []
    if agnostic:
        class_ids = [None]
    else:
        class_ids = np.unique(dets[:, 6]).astype(np.int32).tolist()

    for cid in class_ids:
        if cid is None:
            cls_dets = dets
        else:
            cls_dets = dets[dets[:, 6] == cid]
        if cls_dets.shape[0] == 0:
            continue
        boxes = []
        scores = []
        for row in cls_dets:
            cx, cy, w, h, th = row[:5]
            boxes.append(((float(cx), float(cy)), (float(w), float(h)), float(th * 180.0 / np.pi)))
            scores.append(float(row[5]))
        idx = cv2.dnn.NMSBoxesRotated(boxes, scores, conf_thres, iou_thres)
        if len(idx) > 0:
            kept.append(cls_dets[idx.flatten()])

    if not kept:
        return np.zeros((0, 7), dtype=np.float32)

    out = np.concatenate(kept, axis=0)
    if out.shape[0] > max_det:
        out = out[np.argsort(-out[:, 5])[:max_det]]
    return out


def get_color(class_id, num_classes=80):
    """为不同类别生成不同的颜色"""
    np.random.seed(class_id)
    return tuple(map(int, np.random.randint(0, 255, 3)))


def draw_poly_with_label(frame, poly, conf, cls, class_names=None, thickness=2):
    """
    绘制旋转框和标签
    Args:
        frame: 图像
        poly: 8个点坐标 [x1,y1,x2,y2,x3,y3,x4,y4]
        conf: 置信度
        cls: 类别ID
        class_names: 类别名称列表
        thickness: 线条粗细
    """
    pts = poly.reshape(4, 2).astype(np.int32)
    color = get_color(int(cls))
    
    # 绘制旋转框
    cv2.polylines(frame, [pts.reshape((-1, 1, 2))], True, color, thickness=thickness)
    
    # 准备标签文本
    if class_names and int(cls) < len(class_names):
        label = f"{class_names[int(cls)]}: {conf:.2f}"
    else:
        label = f"cls{int(cls)}: {conf:.2f}"
    
    # 计算标签位置（使用多边形的最小外接矩形的左上角）
    x_coords = pts[:, 0]
    y_coords = pts[:, 1]
    x_min, y_min = int(x_coords.min()), int(y_coords.min())
    
    # 获取文本大小
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
    
    # 绘制标签背景
    label_y = max(y_min - 10, text_height + 5)
    cv2.rectangle(frame, 
                  (x_min, label_y - text_height - baseline - 5),
                  (x_min + text_width + 5, label_y + baseline),
                  color, -1)
    
    # 绘制文本
    cv2.putText(frame, label, 
                (x_min + 2, label_y - 5),
                font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)


def export_rknn_inference(img):
    rknn = RKNN(verbose=False)
    print('--> Config model')
    # 配置模型初始化参数
    cfg_kwargs = {}
    if [0.0, 0.0, 0.0] is not None:
        cfg_kwargs["mean_values"] = [0.0, 0.0, 0.0]
    if [255.0, 255.0, 255.0] is not None:
        cfg_kwargs["std_values"] = [255.0, 255.0, 255.0]
    ret = rknn.config(quantized_algorithm='normal', 
                        quantized_method='channel', 
                        target_platform='rk3588',
                        dynamic_input=None,
                        **cfg_kwargs
                    )
    if ret != 0:
        print('Config model failed!')
        exit(ret)

    print('Config model done')
    # 加载模型
    print('--> Loading model')
    ret = rknn.load_onnx(model=ONNX_MODEL,
                            inputs=['images'],
                            input_size_list=[[1, 3, 640, 640]]
                        )
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('Load model done')
    # 构建模型
    print('--> Building model')
    ret = rknn.build(do_quantization=QUANTIZE_ON, dataset=DATASET)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('Build model done')
    # 导出rknn模型
    print('--> Export rknn model')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print(f'Export rknn model done in: ' + RKNN_MODEL)
    # 精度分析(可选)
    if ret != 0:
        print('generate codes failed!')
        exit(ret)    
    # 初始化rknn仿真环境
    print('--> Init runtime environment')
    ret = rknn.init_runtime()
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('Init runtime environment done')
    # 运行rknn模型
    print('--> Running model')
    outputs = rknn.inference(inputs=[img], data_format="nchw")
    rknn.release()
    print('Running model done')
    return outputs

if __name__ == '__main__':
    # 获取类别名称
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    anchors = np.array(meta["anchors"], dtype=np.float32)
    strides = np.array(meta["stride"], dtype=np.float32)
    class_names = meta.get("names", None)
    print("Program started")
    img_src = cv2.imread(IMA_PATH)
    if img_src is None:
        print("Error: Cannot load image")
        exit()
    print(f"Image loaded, shape: {img_src.shape}")

    blob, ratio, pad = preprocess(img_src, IMG_SIZE)
    outputs = export_rknn_inference(blob)
    raw_outputs = [o.astype(np.float32) for o in outputs]
    pred = decode_heads(raw_outputs, anchors, strides)
    det = nms_obb_np(pred, OBJ_THRESH, NMS_THRESH, agnostic=False, multi_label=True)
    polys = np.zeros((0, 10), dtype=np.float32)
    if det.shape[0]:
        poly = rbox2poly(det[:, :5])
        poly = scale_polys(blob.shape[2:], poly, img_src.shape, ratio_pad=(ratio, pad)).round()
        polys = np.concatenate([poly, det[:, 5:7]], axis=1)  # [poly, conf, cls]
    
    result_img = img_src.copy()
    for row in polys:
        poly = row[:8]
        conf = row[8]
        cls = int(row[9])
        draw_poly_with_label(result_img, poly, conf, cls, class_names, thickness=2)
    
    overlay = result_img.copy()
    cv2.rectangle(overlay, (5, 5), (400, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, result_img, 0.4, 0, result_img)
    cv2.imwrite("./result.jpg", result_img)

    # 打印详细信息
    if polys.shape[0] > 0:
        print(f"✓ {os.path.basename(IMA_PATH)} -> result image")
        print(f"  检测数量: {polys.shape[0]}")
        for i, row in enumerate(polys):
            conf = row[8]
            cls = int(row[9])
            cls_name = class_names[cls] if class_names and cls < len(class_names) else f"cls{cls}"
            print(f"  [{i+1}] {cls_name}: {conf:.3f}")
    else:
        print("无检测结果")