# train_cnn.py — 只训练 smallcnn；匹配 get_dataset.py / get_model.py
# 输出与检查点按 run_name（smallcnn_sz{img}[_tag]）分目录保存，避免覆盖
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
    p = argparse.ArgumentParser(description="Train smallcnn defined in get_model.py")
    # 数据
    p.add_argument("--data_root", type=str, default="./dataset",
                   help="数据根目录（包含 train/ val/ test[可选]）")
    p.add_argument("--use_legacy", action="store_true",
                   help="使用 get_dataset() 从 Data/Train_Data 加载数组训练（兼容旧版）")

    # 训练超参
    p.add_argument("--img_size", type=int, default=64, help="smallcnn 默认 64，可设 96/128 等")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_frac", type=float, default=1.0,
                   help="每个 epoch 使用训练数据比例 (0,1]，如 0.3 仅用 30% 批次")
    p.add_argument("--tag", type=str, default="",
                   help="可选实验标签（如 v1、augA），用于区分多次实验")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # —— 固定 smallcnn ——（与 get_model.py 的 arch 取值一致）
    arch = "smallcnn"

    # —— 运行名：按架构 + 尺寸 + 标签，隔离输出，避免覆盖 ——
    run_name = f"{arch}_sz{args.img_size}" + (f"_{args.tag}" if args.tag else "")
    ckpt_dir = os.path.join("Data", "Checkpoints", run_name)
    model_dir = os.path.join("Data", "Model", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # =================== 数据 ===================
    if not args.use_legacy:
        # 目录版（Project2）：自动 one-hot（categorical）标签
        train_flow, val_flow, class_names = build_generators(
            data_root=args.data_root,
            img_size=args.img_size,
            batch_size=args.batch_size,
            aug=True,
            arch=arch,  # smallcnn 的标准化/增强路径
        )
        num_classes = len(class_names)

        # smallcnn + categorical（与生成器一致）
        model = get_model(
            num_classes=num_classes,
            arch=arch,
            input_size=args.img_size,
            lr=args.lr,
            label_mode="categorical",
            pretrained=False,         # smallcnn 不涉及预训练
            train_backbone=False,     # smallcnn 无主干微调
        )

        steps_per_epoch = max(1, math.ceil((train_flow.samples * args.train_frac) / args.batch_size))
        val_steps = max(1, math.ceil(val_flow.samples / args.batch_size))

        train_data = train_flow
        val_data = val_flow

    else:
        # 旧版数组：Data/Train_Data（Y 为 one-hot）
        X, X_val, Y, Y_val = get_dataset(dataset_path="Data/Train_Data")
        num_classes = Y.shape[1] if Y.ndim == 2 else int(np.max(Y) + 1)

        model = get_model(
            num_classes=num_classes,
            arch=arch,
            input_size=args.img_size,
            lr=args.lr,
            label_mode="categorical",
            pretrained=False,
            train_backbone=False,
        )

        steps_per_epoch = max(1, math.ceil((X.shape[0] * args.train_frac) / args.batch_size))
        val_steps = max(1, math.ceil(X_val.shape[0] / args.batch_size))

        # tf.data pipeline
        train_data = tf.data.Dataset.from_tensor_slices((X, Y))\
            .shuffle(1000, seed=args.seed).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
        val_data = tf.data.Dataset.from_tensor_slices((X_val, Y_val))\
            .batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    # =================== 回调 ===================
    ckpt = ModelCheckpoint(
        filepath=os.path.join(ckpt_dir, "best_weights.h5"),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
        mode="min",
        verbose=1,
    )
    tb = TensorBoard(log_dir=os.path.join(ckpt_dir, "logs"))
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

    # =================== 保存（整模型 + 结构/权重）===================
    # save_model() 会在 model_dir 下生成：
    #   model.h5  /  model.json  /  weights.h5
    save_model(model, save_dir=model_dir)
    print(f"[INFO] 训练完成。最优权重已保存到 {os.path.join(ckpt_dir, 'best_weights.h5')}")
    print(f"[INFO] 整模型与结构/权重已保存到 {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())