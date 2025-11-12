# auto_fix_and_submit.py
import os, numpy as np, pandas as pd
from glob import glob
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

MODEL_PATH = "Data/Model/model_best.keras"
VAL_CAT = "datasets/val/cat"
VAL_DOG = "datasets/val/dog"
TEST_DIR = "datasets/test"
OUT_CSV  = "submission.csv"
IMG_SIZE = 224
SAMPLE_N = 24  # 每类抽样多少张做诊断

def prep(path, mode):
    img = image.load_img(path, target_size=(IMG_SIZE, IMG_SIZE), color_mode="rgb")
    x = image.img_to_array(img)
    if mode == "resnet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        x = preprocess_input(x)
    else:
        x = x / 255.0
    return np.expand_dims(x.astype("float32"), 0)

def mean_confidence(model, files, mode):
    probs = []
    for p in files:
        probs.append(model.predict(prep(p, mode), verbose=0)[0])
    return np.array(probs).mean(0) if probs else np.array([0.5,0.5])

def decide_settings(model):
    # 1) 读类名（以训练时保存的为准）
    classes_path = "Data/Model/classes.txt"
    if os.path.exists(classes_path):
        with open(classes_path, "r", encoding="utf-8") as f:
            class_names = [ln.strip() for ln in f if ln.strip()]
    else:
        class_names = ["cat","dog"]  # fallback

    # 2) 抽样验证集
    cat_files = sorted(glob(os.path.join(VAL_CAT, "*")))[:SAMPLE_N]
    dog_files = sorted(glob(os.path.join(VAL_DOG, "*")))[:SAMPLE_N]
    if not cat_files or not dog_files:
        print("[WARN] 诊断使用的 val 样本不足，直接按 classes.txt 和 rescale 推断。")
        return class_names, "rescale"

    # 3) 两种预处理分别测
    res = {}
    for mode in ["rescale", "resnet50"]:
        m_cat = mean_confidence(model, cat_files, mode)
        m_dog = mean_confidence(model, dog_files, mode)
        # 假设 index0/1 == classes.txt 顺序
        idx_cat = 0
        idx_dog = 1
        score = m_cat[idx_cat] + m_dog[idx_dog]  # 越大越说明一致
        res[mode] = (score, m_cat, m_dog)

    # 4) 选分数更高的预处理
    (best_mode, (best_score, mcat, mdog)) = max(res.items(), key=lambda x: x[1][0])
    print(f"[DIAG] rescale score={res['rescale'][0]:.4f}, resnet50 score={res['resnet50'][0]:.4f}")
    print(f"[DIAG] with mode={best_mode}: mean(cat_imgs)={np.round(mcat,4)}, mean(dog_imgs)={np.round(mdog,4)}")

    # 5) 如果发现“类名顺序可能相反”，就反转
    # 条件：猫图的最大维不在 index0，或狗图的最大维不在 index1
    if np.argmax(mcat) != 0 or np.argmax(mdog) != 1:
        print("[DIAG] 猫/狗在输出上的索引似乎与 classes.txt 不一致，反转类名顺序以适配模型输出。")
        class_names = class_names[::-1]

    return class_names, best_mode

def predict_one(model, path, class_names, mode):
    prob = model.predict(prep(path, mode), verbose=0)[0]
    return class_names[int(np.argmax(prob))]

def main():
    print(f"[INFO] Loading model: {MODEL_PATH}")
    model = load_model(MODEL_PATH, compile=False)

    class_names, mode = decide_settings(model)
    print(f"[INFO] Using class_names={class_names}, preproc_mode={mode}")

    # 小健诊：打印前5张 test 概率
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg",".jpeg",".png"))])
    for fname in test_files[:5]:
        p = os.path.join(TEST_DIR, fname)
        prob = model.predict(prep(p, mode), verbose=0)[0]
        print(f"[DEBUG] {fname:>20}: probs={np.round(prob,4)}, pred={class_names[int(np.argmax(prob))]}")

    # 生成 submission.csv
    results = []
    for fname in test_files:
        p = os.path.join(TEST_DIR, fname)
        label = predict_one(model, p, class_names, mode)
        results.append({"id": fname, "label": label})
    pd.DataFrame(results).to_csv(OUT_CSV, index=False)
    print(f"[INFO] Saved predictions to {OUT_CSV}")

if __name__ == "__main__":
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH","true")
    main()