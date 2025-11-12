# find_misclassified.py — batch & aligned (ResNet50 preprocess)
import os, shutil, numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input  # ✅ 用 ResNet50 预处理

MODEL_PATH = "Data/Model/model_best.keras"
VAL_DIR    = "datasets/val"         # val/cat/*.jpg, val/dog/*.jpg
OUT_DIR    = "misclassified"
IMG_SIZE   = 224
BATCH      = 64

print(f"[INFO] Loading: {MODEL_PATH}")
model = load_model(MODEL_PATH, compile=False)

# ✅ 与训练一致：使用 ResNet50 的 preprocess_input（不要再用 rescale=1/255）
datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
val_flow = datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    class_mode="categorical",
    shuffle=False,
    batch_size=BATCH,
)

# 类别顺序（保持 data generator 的顺序，不要反转）
print("[DEBUG] class_indices:", val_flow.class_indices)  # 应打印 {'cat':0,'dog':1}
y_true   = val_flow.classes
idx2cls  = {v: k for k, v in val_flow.class_indices.items()}
cls_names = [idx2cls[i] for i in range(len(idx2cls))]
print("[INFO] class order:", cls_names)  # 预期 ['cat','dog']

steps = int(np.ceil(val_flow.samples / float(BATCH)))
y_prob = model.predict(val_flow, steps=steps, verbose=1)
y_pred = y_prob.argmax(axis=1)

print("\n[Confusion Matrix]\n", confusion_matrix(y_true, y_pred))
print("\n[Classification Report]\n",
      classification_report(y_true, y_pred, target_names=cls_names, digits=4))

# 导出错分样例（每种错分最多保存 5 张）
mis_idx = np.where(y_true != y_pred)[0]
print(f"\n[INFO] misclassified: {len(mis_idx)}")
os.makedirs(OUT_DIR, exist_ok=True)
filepaths = [os.path.join(VAL_DIR, f) for f in val_flow.filenames]

keep_each = 5
kept = {}
for i in mis_idx:
    t = idx2cls[y_true[i]]; p = idx2cls[y_pred[i]]
    key = f"{t}2{p}"
    if kept.get(key, 0) >= keep_each:
        continue
    src = filepaths[i]
    dst = os.path.join(OUT_DIR, f"{t}_as_{p}_{os.path.basename(src)}")
    try:
        shutil.copyfile(src, dst)
        kept[key] = kept.get(key, 0) + 1
    except Exception as e:
        print("[WARN] copy fail:", e)

print(f"[INFO] saved examples -> {OUT_DIR}/")