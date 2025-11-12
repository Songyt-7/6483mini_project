# evaluate_model.py
from tensorflow.keras.models import load_model
from get_dataset import build_generators
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# # 1. 加载最优模型
# model = load_model("Data/Model/model_best.keras")
# 1加载 SmallCNN 模型
model = load_model("Data/Model/smallcnn_sz64_v1/model.h5")
# # 2. 构建验证集
# _, val_flow, class_names = build_generators(
#     data_root="./datasets", img_size=224, batch_size=32, arch="resnet50", aug=False
# )
# 2. 构建验证集（对应 smallcnn 输入）
_, val_flow, class_names = build_generators(
    data_root="./datasets", img_size=64, batch_size=32, arch="smallcnn", aug=False
)
# 3. 预测
y_true = val_flow.classes
y_pred_prob = model.predict(val_flow, verbose=0)
y_pred = np.argmax(y_pred_prob, axis=1)

# 4. 打印评估报告
print("✅ Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
print("\n✅ Confusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(cm)

# 5. 画混淆矩阵
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()