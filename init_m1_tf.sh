#!/usr/bin/env bash
# init_m1_tf.sh — Apple Silicon (M1/M2) 一键安装 TF + Metal + 依赖 + 自检
# 用法：
#   bash init_m1_tf.sh                # 默认 env 名称：catdog-m1，Python 3.10
#   bash init_m1_tf.sh myenv 3.11     # 自定义 env 与 Python 版本

set -euo pipefail

ENV_NAME="${1:-catdog-m1}"
PY_VER="${2:-3.10}"
TF_MACOS_VER="2.15.*"
TF_METAL_VER="1.1.*"

echo "=== 0) 检查架构 ==="
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "❌ 当前终端架构是 $ARCH（疑似 Rosetta）。请用原生 arm64 终端再运行。"
  echo "  提示：Spotlight 搜索“终端”，确保未勾选“使用 Rosetta 打开”。"
  exit 1
fi
echo "✅ 架构：$ARCH"

echo "=== 1) 检查 conda 并启用 shell hook ==="
if ! command -v conda >/dev/null 2>&1; then
  echo "❌ 未检测到 conda。请先安装 Miniforge/Anaconda 后重试。"
  echo "   Miniforge 下载：https://github.com/conda-forge/miniforge (选择 arm64 版)"
  exit 1
fi
eval "$(conda shell.bash hook)"

echo "=== 2) 创建并激活环境：$ENV_NAME (Python $PY_VER) ==="
if conda env list | grep -qE "^$ENV_NAME\s"; then
  echo "ℹ️ 环境 $ENV_NAME 已存在，跳过创建。"
else
  conda create -n "$ENV_NAME" "python=$PY_VER" -y
fi
conda activate "$ENV_NAME"

echo "=== 3) 升级 pip 基建 ==="
python -m pip install -U pip setuptools wheel

echo "=== 4) 安装 Apple 版 TensorFlow（Metal 后端）==="
python -m pip install "tensorflow-macos==${TF_MACOS_VER}" "tensorflow-metal==${TF_METAL_VER}"

echo "=== 5) 安装常用依赖 ==="
python -m pip install pillow numpy scikit-learn h5py matplotlib ipykernel

echo "=== 6) 注册 Jupyter 内核（可选）==="
python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python ($ENV_NAME)" >/dev/null 2>&1 || true
echo "✅ 已注册内核：Python ($ENV_NAME)"

echo "=== 7) 若存在 requirements.txt，尝试安装项目依赖（可选）==="
if [[ -f "requirements.txt" ]]; then
  echo "检测到 requirements.txt，开始安装…"
  python -m pip install -r requirements.txt
else
  echo "未发现 requirements.txt，跳过。"
fi

echo "=== 8) GPU / Metal 自检 ==="
python - <<'PY'
import sys, tensorflow as tf
print("Python:", sys.version.split()[0])
print("TF:", tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
print("GPUs:", gpus)
# 简单跑一遍张量运算
x = tf.random.uniform((1024,1024))
y = tf.random.uniform((1024,1024))
z = tf.matmul(x, y)
print("MatMul OK, shape:", z.shape)
PY

echo "=== ✅ 完成！环境已就绪：$ENV_NAME ==="
echo
echo "常用命令示例："
echo "  conda activate $ENV_NAME"
echo "  python train.py --data_root ./datasets --arch smallcnn --img_size 64 --epochs 5 --train_frac 0.3"
echo "  python predict.py ./datasets/test/0001.jpg --img-size 64"
echo
echo "若要训练 ResNet50："
echo "  python train.py --data_root ./datasets --arch resnet50 --img_size 224 --epochs 10 --batch_size 32 --lr 1e-3 --pretrained"