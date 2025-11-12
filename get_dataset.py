# get_dataset.py — 增加 ResNet50 专用预处理；其他保持不变
import os
import numpy as np
from os import listdir
from PIL import Image

# --- 新增：兼容导入 tf.keras / keras，并拿到 ResNet50 的 preprocess_input ---
try:
    from tensorflow.keras.utils import to_categorical  # type: ignore
    from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess  # type: ignore
except Exception:
    from keras.utils import to_categorical
    from keras.preprocessing.image import ImageDataGenerator
    from keras.applications.resnet50 import preprocess_input as resnet50_preprocess

# ---------- 单张图读取：训练与预测共享 ----------
def get_img(data_path, img_size=64):
    """读取单张图片：RGB、resize到(img_size,img_size)、归一化到[0,1]、float32"""
    img = Image.open(data_path).convert("RGB")
    img = img.resize((img_size, img_size), resample=Image.BILINEAR)
    arr = np.asarray(img).astype("float32") / 255.0
    return arr

# ---------- 旧结构(Data/Train_Data)的数据加载（如需保留） ----------
def get_dataset(dataset_path='Data/Train_Data'):
    try:
        X = np.load('Data/npy_train_data/X.npy')
        Y = np.load('Data/npy_train_data/Y.npy')
    except:
        labels = sorted([
            d for d in listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, d))
        ])
        print('Categories:\n', labels)
        os.makedirs('Data/Model', exist_ok=True)
        with open('Data/Model/classes.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(labels))

        len_datas = 0
        for label in labels:
            cls_dir = os.path.join(dataset_path, label)
            len_datas += sum(os.path.isfile(os.path.join(cls_dir, f)) for f in listdir(cls_dir))

        X = np.zeros((len_datas, 64, 64, 3), dtype='float32')
        Y = np.zeros(len_datas, dtype='int32')

        idx_map = {label: i for i, label in enumerate(labels)}
        cnt = 0
        for label in labels:
            cls_dir = os.path.join(dataset_path, label)
            for fname in listdir(cls_dir):
                p = os.path.join(cls_dir, fname)
                if not os.path.isfile(p): continue
                try:
                    X[cnt] = get_img(p, img_size=64)
                except Exception as e:
                    print(f"[WARN] skip {p}: {e}")
                    continue
                Y[cnt] = idx_map[label]
                cnt += 1

        X = X[:cnt]; Y = Y[:cnt]
        Y = to_categorical(Y, num_classes=len(labels))

        os.makedirs('Data/npy_train_data', exist_ok=True)
        np.save('Data/npy_train_data/X.npy', X)
        np.save('Data/npy_train_data/Y.npy', Y)

    from sklearn.model_selection import train_test_split
    X, X_test, Y, Y_test = train_test_split(X, Y, test_size=0.1, random_state=42, shuffle=True)
    return X, X_test, Y, Y_test

# ---------- Project2 目录：train|val 读取（新增 arch 分支） ----------
def build_generators(
    data_root="./dataset",
    img_size=64,
    batch_size=32,
    aug=True,
    arch="smallcnn",     # ← 新增：传入架构名以切换预处理
):
    """
    返回 (train_flow, val_flow, class_names)
    目录结构：
      data_root/
        train/<class>/*.jpg
        val/<class>/*.jpg
    - smallcnn: 使用 rescale=1/255
    - resnet50: 使用 keras.applications.resnet50.preprocess_input
    """
    train_dir = os.path.join(data_root, "train")
    val_dir   = os.path.join(data_root, "val")

    if arch.lower() == "resnet50":
        # ResNet50（ImageNet 预训练）要求 caffe 风格预处理
        if aug:
            train_gen = ImageDataGenerator(
                preprocessing_function=resnet50_preprocess,
                rotation_range=15, width_shift_range=0.1, height_shift_range=0.1,
                shear_range=0.05, zoom_range=0.2,
                horizontal_flip=True, fill_mode="nearest",
            )
        else:
            train_gen = ImageDataGenerator(preprocessing_function=resnet50_preprocess)
        val_gen = ImageDataGenerator(preprocessing_function=resnet50_preprocess)
    else:
        # 小型 CNN：简单 /255 归一化即可
        if aug:
            train_gen = ImageDataGenerator(
                rescale=1.0/255.0,
                rotation_range=10, width_shift_range=0.1, height_shift_range=0.1,
                shear_range=0.05, zoom_range=0.1,
                horizontal_flip=True, fill_mode="nearest",
            )
        else:
            train_gen = ImageDataGenerator(rescale=1.0/255.0)
        val_gen = ImageDataGenerator(rescale=1.0/255.0)

    train_flow = train_gen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        color_mode="rgb",
        class_mode="categorical",      # 如要“严格二分类”，这里可改 'binary'
        batch_size=batch_size,
        shuffle=True,
    )
    val_flow = val_gen.flow_from_directory(
        val_dir,
        target_size=(img_size, img_size),
        color_mode="rgb",
        class_mode="categorical",      # 如要“严格二分类”，这里可改 'binary'
        batch_size=batch_size,
        shuffle=False,
    )

    # 保存类名（按索引顺序）
    index_to_class = {v: k for k, v in train_flow.class_indices.items()}
    class_names = [index_to_class[i] for i in range(len(index_to_class))]
    os.makedirs("Data/Model", exist_ok=True)
    with open("Data/Model/classes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

    return train_flow, val_flow, class_names

def list_test_images(data_root="./dataset"):
    import glob, os
    test_dir = os.path.join(data_root, "test")
    paths = sorted(glob.glob(os.path.join(test_dir, "*")))
    paths = [p for p in paths if os.path.isfile(p)]
    return paths

def build_test_array(data_root="./dataset", img_size=64, return_ids=True):
    paths = list_test_images(data_root)
    X = np.zeros((len(paths), img_size, img_size, 3), dtype=np.float32)
    ids = []
    for i, p in enumerate(paths):
        X[i] = get_img(p, img_size=img_size)
        if return_ids:
            ids.append(os.path.splitext(os.path.basename(p))[0])
    return (X, ids) if return_ids else X