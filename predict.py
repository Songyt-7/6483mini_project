# predict.py — TF2/tf.keras 版；匹配 get_dataset.py / get_model.py / train.py；符合 Project2
import os
import sys
import argparse
import numpy as np
from tensorflow.keras.models import load_model, model_from_json
from get_dataset import get_img  # 与训练保持一致的预处理（RGB/resize/归一化）

MODEL_DIR = "Data/Model"
CLASSES_TXT = os.path.join(MODEL_DIR, "classes.txt")
MODEL_H5    = os.path.join(MODEL_DIR, "model.h5")
MODEL_JSON  = os.path.join(MODEL_DIR, "model.json")
WEIGHTS_H5  = os.path.join(MODEL_DIR, "weights.h5")


def load_class_names(path: str) -> list:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing class file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        names = [ln.strip() for ln in f if ln.strip()]
    if len(names) == 0:
        raise ValueError("classes.txt is empty.")
    return names


def load_model_any():
    """
    兼容两种保存方式：
    1) Data/Model/model.h5（整模型）—优先使用
    2) Data/Model/model.json + Data/Model/weights.h5
    """
    if os.path.exists(MODEL_H5):
        return load_model(MODEL_H5)

    if os.path.exists(MODEL_JSON) and os.path.exists(WEIGHTS_H5):
        with open(MODEL_JSON, "r", encoding="utf-8") as f:
            m = model_from_json(f.read())
        m.load_weights(WEIGHTS_H5)
        return m

    raise FileNotFoundError(
        "Cannot find trained model. Expected one of:\n"
        f" - {MODEL_H5}\n"
        f" - {MODEL_JSON} + {WEIGHTS_H5}"
    )


def parse_args():
    ap = argparse.ArgumentParser(
        description="Single-image prediction. Example: python predict.py ./dataset/test/0001.jpg --img-size 64"
    )
    ap.add_argument("image_path", type=str, help="Path to image file")
    ap.add_argument("--img-size", type=int, default=None,
                    help="Resize size. If omitted, will infer from model input shape.")
    return ap.parse_args()


def main():
    args = parse_args()

    # 1) 读取类别名（与训练时保存一致）
    class_names = load_class_names(CLASSES_TXT)

    # 2) 加载模型
    model = load_model_any()

    # 3) 确定输入尺寸（若未指定，则从模型输入形状推断）
    #    典型形状：(None, H, W, 3)
    if args.img_size is None:
        try:
            h, w = model.input_shape[1], model.input_shape[2]
            if h is None or w is None:
                raise ValueError
            img_size = int(h)  # 假定方形输入
        except Exception:
            # 兜底：小型 CNN 默认 64；若是 ResNet50 训练的模型，建议传入 224
            img_size = 64
    else:
        img_size = int(args.img_size)

    # 4) 读图 + 预处理（与训练保持一致：RGB/resize/float32/[0,1]）
    arr = get_img(args.image_path, img_size=img_size)  # (H, W, 3)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    X = np.expand_dims(arr, axis=0)  # (1, H, W, 3)

    # 5) 推理与解码
    probs = model.predict(X, verbose=0)

    # 判断是二分类(sigmoid输出1维)还是多分类(softmax输出num_classes维)
    if probs.shape[-1] == 1:
        # 二分类（Sigmoid）：输出一个数，表示“类1”的概率
        p1 = float(probs[0, 0])
        idx = 1 if p1 >= 0.5 else 0
        label = class_names[idx]
        conf = p1 if idx == 1 else (1.0 - p1)
    else:
        # 多分类（Softmax）
        idx = int(np.argmax(probs, axis=1)[0])
        label = class_names[idx]
        conf = float(probs[0, idx])

    print(f"It is a {label} ! (conf={conf:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())