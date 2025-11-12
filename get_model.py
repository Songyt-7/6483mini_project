# get_model.py  — TF2 / tf.keras 版，二/多分类自动切换，支持 smallcnn / resnet50
import os
from typing import Literal

# 优先用 tf.keras；若不可用再回退到独立 keras
try:
    from tensorflow.keras import layers, models  # type: ignore
    from tensorflow.keras.applications import ResNet50  # type: ignore
    try:
        # TF 2.11+ 推荐的 legacy 优化器（M1/M2 更快更稳）
        from tensorflow.keras.optimizers.legacy import Adam as TFAdam  # type: ignore
    except Exception:
        # 个别环境没有 legacy 子模块时，退回常规 Adam
        from tensorflow.keras.optimizers import Adam as TFAdam  # type: ignore
except Exception:
    from keras import layers, models
    from keras.applications import ResNet50
    from keras.optimizers import Adam as TFAdam


# -------------------------- 保存（兼容两种方式） --------------------------
def save_model(model, save_dir: str = "Data/Model"):
    """
    同时保存：
    1) 整模型（推荐预测加载）：Data/Model/model.h5
    2) 结构 + 权重（兼容旧predict.py）：Data/Model/model.json / weights.h5
    """
    os.makedirs(save_dir, exist_ok=True)
    # 1) 整模型
    model.save(os.path.join(save_dir, "model.h5"))
    # 2) 结构 + 权重
    with open(os.path.join(save_dir, "model.json"), "w", encoding="utf-8") as f:
        f.write(model.to_json())
    model.save_weights(os.path.join(save_dir, "weights.h5"))
    print(f"[INFO] Model saved to: {save_dir}/model.h5 & (model.json + weights.h5)")


# -------------------------- 两个备选架构 --------------------------
def _small_cnn(input_shape, out_units: int, out_activation: str):
    x = inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(out_units, activation=out_activation)(x)
    return models.Model(inp, out, name="smallcnn")


def _resnet50_head(input_shape, out_units: int, out_activation: str,
                   pretrained: bool = True, train_backbone: bool = False):
    base = ResNet50(
        include_top=False,
        weights="imagenet" if pretrained else None,
        input_shape=input_shape,
        pooling="avg",
    )
    base.trainable = train_backbone
    x = base.output
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(out_units, activation=out_activation)(x)
    return models.Model(base.input, out, name="resnet50_head")


# -------------------------- 主入口：自动选择输出/损失 --------------------------
def get_model(
    num_classes: int,
    arch: Literal["smallcnn", "resnet50"] = "smallcnn",
    input_size: int = 64,
    lr: float = 1e-3,
    label_mode: Literal["auto", "binary", "categorical"] = "auto",
    pretrained: bool = True,
    train_backbone: bool = False,
):
    """
    参数：
    - num_classes: 类别数；二分类传 2；CIFAR-10 传 10
    - arch: "smallcnn" 或 "resnet50"
    - input_size: smallcnn 通常 64；resnet50 建议 224
    - label_mode:
        - "auto":  二分类→binary；多分类→categorical（推荐）
        - "binary": 强制使用 sigmoid + binary_crossentropy（标签应为标量0/1）
        - "categorical": 强制使用 softmax + categorical_crossentropy（标签应为 one-hot）
    - pretrained: resnet50 是否加载 ImageNet 预训练
    - train_backbone: 是否微调 resnet 主干
    """
    # 决定输出层与损失
    if label_mode == "auto":
        label_mode = "binary" if num_classes == 2 else "categorical"

    if label_mode == "binary":
        out_units, out_activation, loss_name = 1, "sigmoid", "binary_crossentropy"
    else:
        out_units, out_activation, loss_name = num_classes, "softmax", "categorical_crossentropy"

    # 输入形状
    input_shape = (input_size, input_size, 3)

    # 构建模型
    if arch == "smallcnn":
        model = _small_cnn(input_shape, out_units, out_activation)
    elif arch == "resnet50":
        # 给点贴士：若没显式传 224，这里不强行改，交由 train.py 控制
        model = _resnet50_head(input_shape, out_units, out_activation,
                               pretrained=pretrained, train_backbone=train_backbone)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    # 编译
    opt = TFAdam(learning_rate=lr if 'lr' in locals() else 1e-3)
    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
# 二分类严格范式时把 loss 换成 'binary_crossentropy'
    return model