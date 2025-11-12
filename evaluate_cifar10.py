# evaluate_cifar10.py —— 评估与训练完全同构（含 ResNet50 预处理）
import os, json, numpy as np, tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from train_cifar10 import build_cifar10_datasets
from get_model import get_model

CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def load_class_names(outdir):
    p = os.path.join(outdir, "class_names.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return CLASS_NAMES

def main(weights_path, outdir, img_size=224, batch_size=128, seed=42, val_ratio=0.1):
    os.makedirs(outdir, exist_ok=True)

    # 1) 数据（与训练脚本一致；关键：use_resnet_preprocess=True）
    (_ds_train, _ds_val, ds_test,
     _spe, _vsteps, test_steps,
     num_classes, class_names) = build_cifar10_datasets(
        img_size=img_size,
        batch_size=batch_size,
        seed=seed,
        val_ratio=val_ratio,
        use_resnet_preprocess=True  # ←← 必须打开，与你训练 ResNet50+pretrained 保持一致
    )
    names = class_names or load_class_names(outdir)

    # 简单 sanity check：检查输入分布范围（预处理后应在大约 [-123, +151]）
    for xb, _ in ds_test.take(1):
        vmin = float(tf.reduce_min(xb).numpy())
        vmax = float(tf.reduce_max(xb).numpy())
        print(f"[DEBUG] test batch value range after preprocess: [{vmin:.2f}, {vmax:.2f}]")

    # 2) 构图（保持与训练相同的配置）
    model = get_model(
        num_classes=num_classes,
        arch="resnet50",
        input_size=img_size,
        lr=1e-3,
        label_mode="categorical",
        pretrained=True,        # 训练用了 --pretrained
        train_backbone=True     # 训练用了 --train_backbone 就保持 True；否则设 False
    )

    # 3) 加载权重
    weights_path = os.path.expanduser(weights_path)
    print("[INFO] Loading weights:", weights_path)
    model.load_weights(weights_path)

    # 4) 编译（评估所需的度量）
    model.compile(loss="categorical_crossentropy", metrics=["accuracy"])

    # 5) 评估
    print("[INFO] Evaluating on test set…")
    loss, acc = model.evaluate(ds_test, steps=test_steps, verbose=1)
    print(f"[INFO] Test loss={loss:.4f}, acc={acc:.4f}")

    # 6) 详细报告 + 混淆矩阵
    probs = model.predict(ds_test, steps=test_steps, verbose=0)
    y_pred = probs.argmax(axis=1)

    y_true = []
    for _, y in ds_test:
        y_true.append(np.argmax(y.numpy(), axis=1))
    y_true = np.concatenate(y_true, axis=0)

    print("\n========== Classification Report ==========")
    print(classification_report(y_true, y_pred, target_names=names, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    np.save(os.path.join(outdir, "confusion_matrix.npy"), cm)

    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"CIFAR-10 Confusion Matrix (Acc={acc:.4f})")
    plt.colorbar()
    tick = np.arange(len(names))
    plt.xticks(tick, names, rotation=45, ha="right")
    plt.yticks(tick, names)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    fig_path = os.path.join(outdir, "confusion_matrix.png")
    plt.savefig(fig_path, dpi=200)
    print(f"[INFO] Confusion matrix saved to {fig_path}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, default="~/Checkpoints_CIFAR10_Res50/best.weights.h5")
    p.add_argument("--outdir",  type=str, default="~/Checkpoints_CIFAR10_Res50")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.1)
    a = p.parse_args()
    main(os.path.expanduser(a.weights), os.path.expanduser(a.outdir),
         a.img_size, a.batch_size, a.seed, a.val_ratio)