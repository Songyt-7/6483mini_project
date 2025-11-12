# train_cifar10.py — TF2 / tf.keras 版；兼容 Keras 3，CIFAR-10 十分类
import os, math, argparse, random, json
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, TensorBoard, EarlyStopping, ReduceLROnPlateau
)
from get_model import get_model, save_model


# -------------------- 随机种子 --------------------
def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


# -------------------- 参数解析 --------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", type=str, default="smallcnn", choices=["smallcnn", "resnet50"],
                   help="模型结构：smallcnn（32×32）或 resnet50（建议 224×224）")
    p.add_argument("--img_size", type=int, default=32, help="smallcnn=32；resnet50 建议 224")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", action="store_true", help="resnet50 是否加载 ImageNet 预训练")
    p.add_argument("--train_backbone", action="store_true", help="resnet50 是否微调主干（默认冻结）")
    p.add_argument("--train_frac", type=float, default=1.0,
                   help="每个 epoch 使用的训练数据比例（0~1]，如 0.3 表示只用 30% batch")
    p.add_argument("--val_ratio", type=float, default=0.1,
                   help="从 CIFAR-10 训练集划出验证集比例（默认 0.1 → 45k/5k）")
    p.add_argument("--outdir", type=str, default="Data/Checkpoints_CIFAR10",
                   help="保存最优权重、日志与配置的目录")
    return p.parse_args()


# -------------------- CIFAR-10 数据集 --------------------
def build_cifar10_datasets(img_size: int, batch_size: int, seed: int,
                           val_ratio: float = 0.1,
                           use_resnet_preprocess: bool = False):
    from tensorflow.keras.datasets import cifar10
    from tensorflow.keras.utils import to_categorical
    from math import floor

    if use_resnet_preprocess:
        from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess

    # 1) 读取
    (x_train_all, y_train_all), (x_test, y_test) = cifar10.load_data()
    num_classes = 10
    class_names = ["airplane","automobile","bird","cat","deer",
                   "dog","frog","horse","ship","truck"]

    # 2) 切分 train/val
    n_all = x_train_all.shape[0]
    n_val = int(floor(n_all * val_ratio))
    rng = np.random.default_rng(seed)
    idx = np.arange(n_all); rng.shuffle(idx)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    x_train, y_train = x_train_all[train_idx], y_train_all[train_idx]
    x_val,   y_val   = x_train_all[val_idx],   y_train_all[val_idx]

    # 3) 归一化 + one-hot
    x_train = x_train.astype("float32") / 255.0
    x_val   = x_val.astype("float32")   / 255.0
    x_test  = x_test.astype("float32")  / 255.0
    y_train = to_categorical(y_train, num_classes)
    y_val   = to_categorical(y_val,   num_classes)
    y_test  = to_categorical(y_test,  num_classes)

    # 4) 数据增强（train）；确定性 resize（val/test）
    aug_layers = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.ZeroPadding2D(4),
        tf.keras.layers.RandomCrop(min(32, img_size), min(32, img_size), seed=seed),
    ], name="cifar10_aug")
    if img_size > 32:
        aug_layers.add(tf.keras.layers.Resizing(img_size, img_size))

    eval_resize = (
        tf.keras.layers.Resizing(img_size, img_size) if img_size != 32
        else tf.keras.layers.Lambda(lambda x: x)
    )

    def map_train(x, y):
        x = aug_layers(x, training=True)
        if use_resnet_preprocess:
            x = x * 255.0                 # 预处理函数期望 0–255
            x = resnet50_preprocess(x)
        return x, y

    def map_eval(x, y):
        x = eval_resize(x)
        if use_resnet_preprocess:
            x = x * 255.0
            x = resnet50_preprocess(x)
        return x, y

    AUTOTUNE = tf.data.AUTOTUNE
    ds_train = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                .shuffle(10000, seed=seed).batch(batch_size)
                .map(map_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE))
    ds_val   = (tf.data.Dataset.from_tensor_slices((x_val, y_val))
                .batch(batch_size).map(map_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE))
    ds_test  = (tf.data.Dataset.from_tensor_slices((x_test, y_test))
                .batch(batch_size).map(map_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE))

    steps_per_epoch = math.ceil(len(x_train)/batch_size)
    val_steps  = math.ceil(len(x_val)/batch_size)
    test_steps = math.ceil(len(x_test)/batch_size)
    return ds_train, ds_val, ds_test, steps_per_epoch, val_steps, test_steps, num_classes, class_names


# -------------------- 主函数 --------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    # 混合精度（A5000 建议开启）
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("mixed_float16")
        print("[INFO] Using mixed precision (float16).")
    except Exception:
        print("[WARN] Mixed precision unavailable, continue with float32.")

    if args.arch == "resnet50" and args.img_size < 128:
        print("[INFO] resnet50 通常配合 img_size=224，已自动调整为 224。")
        args.img_size = 224

    os.makedirs(args.outdir, exist_ok=True)
    use_resnet_preprocess = (args.arch == "resnet50" and args.pretrained)

    # ---------- 数据 ----------
    (train_data, val_data, test_data,
     steps_per_epoch, val_steps, test_steps,
     num_classes, class_names) = build_cifar10_datasets(
        img_size=args.img_size,
        batch_size=args.batch_size,
        seed=args.seed,
        val_ratio=args.val_ratio,
        use_resnet_preprocess=use_resnet_preprocess
    )
    steps_per_epoch = max(1, math.ceil(steps_per_epoch * float(args.train_frac)))

    with open(os.path.join(args.outdir, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    # ---------- 模型 ----------
    model = get_model(
        num_classes=num_classes,
        arch=args.arch,
        input_size=args.img_size,
        lr=args.lr,
        label_mode="categorical",
        pretrained=args.pretrained,
        train_backbone=args.train_backbone,
    )

    # ---------- 回调 ----------
    ckpt_path = os.path.join(args.outdir, "best.weights.h5")
    ckpt = ModelCheckpoint(filepath=ckpt_path, monitor="val_loss",
                           save_best_only=True, save_weights_only=True,
                           mode="min", verbose=1)
    tb   = TensorBoard(log_dir=os.path.join(args.outdir, "logs"))
    es   = EarlyStopping(monitor="val_loss", patience=8,
                         restore_best_weights=True, mode="min", verbose=1)
    rlrop= ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                             patience=3, mode="min", verbose=1)

    # ---------- 训练 ----------
    history = model.fit(
        train_data,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_data,
        validation_steps=val_steps,
        callbacks=[ckpt, tb, es, rlrop],
        verbose=1,                   # ⚠️ 已去掉 workers / use_multiprocessing
    )

    # ---------- 测试 ----------
    print("[INFO] 载入验证集最优权重：", ckpt_path)
    model.load_weights(ckpt_path)
    test_metrics = model.evaluate(test_data, steps=test_steps, verbose=1)
    metrics_names = model.metrics_names
    test_report = {k: float(v) for k, v in zip(metrics_names, test_metrics)}
    with open(os.path.join(args.outdir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_report, f, ensure_ascii=False, indent=2)
    print("[INFO] 测试集指标：", test_report)

    # ---------- 保存 ----------
    save_model(model)
    print(f"[INFO] 训练完成。最优权重已保存到 {ckpt_path}")
    print("[INFO] 完整模型已通过 save_model() 导出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())