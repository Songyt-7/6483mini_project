# train.py — TF2/tf.keras 版；匹配 get_dataset.py / get_model.py；符合 Project2
import os
import math
import argparse
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, TensorBoard, EarlyStopping, ReduceLROnPlateau
)

from get_dataset import build_generators, get_dataset  # 两种数据入口：目录 & 旧 Data/Train_Data
from get_model import get_model, save_model


def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_args():
    p = argparse.ArgumentParser()
    # 数据根目录（包含 train/ val/ [test/]）
    p.add_argument("--data_root", type=str, default="./dataset",
                   help="数据根目录（包含 train/ val/ test/ 可选）")
    # 若想继续用旧的 Data/Train_Data + .npy 缓存，开启此开关
    p.add_argument("--use_legacy", action="store_true",
                   help="使用 get_dataset() 从 Data/Train_Data 读取到数组训练")

    # 模型与超参
    p.add_argument("--arch", type=str, default="smallcnn", choices=["smallcnn", "resnet50"])
    p.add_argument("--img_size", type=int, default=64, help="smallcnn=64；resnet50 建议 224")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", action="store_true",
                   help="resnet50 是否加载 ImageNet 预训练")
    p.add_argument("--train_backbone", action="store_true",
                   help="resnet50 是否微调主干（默认冻结）")

    # 只用部分训练数据（每个 epoch 使用的比例 0~1]
    p.add_argument("--train_frac", type=float, default=1.0,
                   help="每个 epoch 使用的训练数据比例（0~1]，如 0.3 表示只用 30% batch")

    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # resnet50 建议更大输入
    if args.arch == "resnet50" and args.img_size < 128:
        print("[INFO] resnet50 通常配合 img_size=224，已自动调整。")
        args.img_size = 224

    os.makedirs("Data/Checkpoints", exist_ok=True)

    # =================== 数据 ===================
    if not args.use_legacy:
        # Project2 目录读取（标签为 one-hot categorical）
        train_flow, val_flow, class_names = build_generators(
            data_root=args.data_root,
            img_size=args.img_size,
            batch_size=args.batch_size,
            aug=True,
            arch=args.arch,
        )
        num_classes = len(class_names)

        # 与生成器的标签（categorical）严格一致
        model = get_model(
            num_classes=num_classes,
            arch=args.arch,
            input_size=args.img_size,
            lr=args.lr,
            label_mode="categorical",
            pretrained=args.pretrained,
            train_backbone=args.train_backbone,
        )

        steps_per_epoch = max(1, math.ceil((train_flow.samples * args.train_frac) / args.batch_size))
        val_steps = max(1, math.ceil(val_flow.samples / args.batch_size))

        train_data = train_flow
        val_data = val_flow

    else:
        # 兼容旧 Data/Train_Data → 数组训练（标签 one-hot）
        X, X_val, Y, Y_val = get_dataset(dataset_path="Data/Train_Data")
        num_classes = Y.shape[1] if Y.ndim == 2 else int(np.max(Y) + 1)

        model = get_model(
            num_classes=num_classes,
            arch=args.arch,
            input_size=args.img_size,
            lr=args.lr,
            label_mode="categorical",
            pretrained=args.pretrained,
            train_backbone=args.train_backbone,
        )

        steps_per_epoch = max(1, math.ceil((X.shape[0] * args.train_frac) / args.batch_size))
        val_steps = max(1, math.ceil(X_val.shape[0] / args.batch_size))

        # 用 tf.data 构建 pipeline
        train_data = tf.data.Dataset.from_tensor_slices((X, Y))\
            .shuffle(1000, seed=args.seed).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
        val_data = tf.data.Dataset.from_tensor_slices((X_val, Y_val))\
            .batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    # =================== 回调 ===================
    ckpt = ModelCheckpoint(
        filepath="Data/Checkpoints/best_weights.h5",
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
        mode="min",
        verbose=1,
    )
    tb = TensorBoard(log_dir="Data/Checkpoints/logs")
    es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, mode="min", verbose=1)
    rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, mode="min", verbose=1)

    # =================== 训练 ===================
    history = model.fit(
        train_data,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_data,
        validation_steps=val_steps,
        callbacks=[ckpt, tb, es, rlrop],
        workers=4,
        use_multiprocessing=False,
        verbose=1,
    )

    # =================== 保存 ===================
    save_model(model)
    print("[INFO] 训练完成。最优权重已保存到 Data/Checkpoints/best_weights.h5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())