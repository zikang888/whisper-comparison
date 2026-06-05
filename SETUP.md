# Linux 环境完整配置文档

本文档详细记录了 Whisper Small vs Large 模型对比训练项目的 Linux 环境配置流程，确保可复现。

---

## 目录

1. [系统要求](#1-系统要求)
2. [基础环境安装](#2-基础环境安装)
3. [Python 环境配置](#3-python-环境配置)
4. [CUDA 与 PyTorch 安装](#4-cuda-与-pytorch-安装)
5. [项目依赖安装](#5-项目依赖安装)
6. [HuggingFace 配置](#6-huggingface-配置)
7. [AISHELL 数据集配置](#7-aishell-数据集配置)
8. [模型下载](#8-模型下载)
9. [环境变量配置](#9-环境变量配置)
10. [运行训练](#10-运行训练)
11. [常见问题解决](#11-常见问题解决)

---

## 1. 系统要求

### 1.1 操作系统
- **推荐**: Ubuntu 20.04 / 22.04 LTS (64-bit)
- **兼容**: CentOS 7+, Debian 11+

### 1.2 硬件要求

| 组件 | 最低配置 | 推荐配置 |
|------|----------|----------|
| CPU | 8 核 | 16 核+ |
| 内存 | 32 GB | 64 GB+ |
| GPU | RTX 3060 (12GB) | RTX 4090 (24GB) |
| 磁盘 | 200 GB SSD | 500 GB SSD |
| 网络 | 10 Mbps | 100 Mbps+ |

### 1.3 GPU 说明

| 模型 | 最低显存 | 说明 |
|------|----------|------|
| whisper-small | 12 GB | 全精度训练 |
| whisper-large | 24 GB | 8-bit 量化 + LoRA |

---

## 2. 基础环境安装

### 2.1 更新系统

```bash
sudo apt update && sudo apt upgrade -y
```

### 2.2 安装编译工具

```bash
sudo apt install -y \
    build-essential \
    cmake \
    gcc \
    g++ \
    make \
    pkg-config \
    git \
    curl \
    wget \
    tar \
    unzip \
    ca-certificates
```

### 2.3 安装音频处理依赖

```bash
sudo apt install -y \
    libsndfile1-dev \
    libasound2-dev \
    portaudio19-dev \
    libportaudio2 \
    libportaudiocpp0 \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswresample-dev \
    sox
```

### 2.4 安装中文语言支持

```bash
sudo apt install -y \
    language-pack-zh-hans \
    fonts-wqy-microhei \
    fonts-wqy-zenhei
```

### 2.5 配置系统区域

```bash
sudo locale-gen zh_CN.UTF-8
echo 'export LANG=zh_CN.UTF-8' >> ~/.bashrc
echo 'export LC_ALL=zh_CN.UTF-8' >> ~/.bashrc
source ~/.bashrc
```

### 2.6 设置时区

```bash
sudo timedatectl set-timezone Asia/Shanghai
```

---

## 3. Python 环境配置

### 3.1 安装 Python 3.10+

```bash
# Ubuntu 22.04 自带 Python 3.10
# 如果使用 Ubuntu 20.04, 需要添加 deadsnakes PPA:
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.10 python3.10-dev python3.10-distutils python3.10-venv
```

### 3.2 安装 pip

```bash
curl -sS https://bootstrap.pypa.io/get-pip.py | sudo python3.10
pip3 --version
```

### 3.3 创建虚拟环境

```bash
# 项目目录
mkdir -p /root/whisper-comparison

# 创建虚拟环境
python3.10 -m venv /root/whisper-comparison/.venv

# 激活虚拟环境
source /root/whisper-comparison/.venv/bin/activate

# 升级 pip
pip install --upgrade pip setuptools wheel
```

### 3.4 配置 pip 国内镜像 (可选，中国大陆用户推荐)

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set install.trusted-host pypi.tuna.tsinghua.edu.cn
```

---

## 4. CUDA 与 PyTorch 安装

### 4.1 检查 GPU 和 NVIDIA 驱动

```bash
nvidia-smi
```

确保 NVIDIA 驱动版本 >= 525.60.13, CUDA 版本 >= 12.0。

**示例输出:**
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 525.105.17   Driver Version: 525.105.17   CUDA Version: 12.0     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  NVIDIA GeForce RTX 4090  Off  | 00000000:01:00.0 Off |                  N/A |
| 30%   45C    P8    30W / 450W |      0MiB / 24564MiB |      0%      Default |
+-------------------------------+----------------------+----------------------+
```

### 4.2 安装 NVIDIA 驱动 (如未安装)

```bash
# Ubuntu 22.04 自动安装
sudo ubuntu-drivers autoinstall
sudo reboot

# 或手动安装指定版本
wget https://us.download.nvidia.com/XFree86/Linux-x86_64/525.105.17/NVIDIA-Linux-x86_64-525.105.17.run
sudo bash NVIDIA-Linux-x86_64-525.105.17.run
```

### 4.3 安装 CUDA Toolkit (可选，PyTorch 自带 CUDA runtime)

```bash
# 如使用 conda
conda install -c nvidia cuda-toolkit=12.1

# 或从 NVIDIA 官网下载
wget https://developer.download.nvidia.com/compute/cuda/12.1.1/local_installers/cuda_12.1.1_530.30.02_linux.run
sudo sh cuda_12.1.1_530.30.02_linux.run
```

### 4.4 安装 PyTorch

```bash
# CUDA 12.1 版本 (推荐)
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 版本
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

### 4.5 验证 PyTorch + CUDA

```bash
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')
print(f'GPU count: {torch.cuda.device_count()}')
print(f'GPU name: {torch.cuda.get_device_name(0)}')
print(f'GPU memory: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')
"
```

**期望输出:**
```
PyTorch: 2.1.0
CUDA available: True
CUDA version: 12.1
GPU count: 1
GPU name: NVIDIA GeForce RTX 4090
GPU memory: 24.0 GB
```

---

## 5. 项目依赖安装

### 5.1 克隆项目

```bash
git clone https://github.com/ziknag888/whisper-comparison.git
cd whisper-comparison
```

### 5.2 安装 Python 依赖

```bash
# 确保在虚拟环境中
source .venv/bin/activate  # 如果使用了虚拟环境

# 安装依赖
pip install -r requirements.txt
```

### 5.3 安装 bitsandbytes (8-bit 量化支持)

```bash
# 标准安装
pip install bitsandbytes>=0.41.0

# 如果标准安装失败，使用预编译包
pip install bitsandbytes==0.41.1 --extra-index-url https://jllllll.github.io/bitsandbytes-windows-webui

# 验证安装
python3 -c "
import bitsandbytes as bnb
print(f'bitsandbytes version: {bnb.__version__}')
print(f'CUDA support: {bnb.cuda_setup.CUDA_VERSION}')
"
```

### 5.4 安装 peft (LoRA 支持)

```bash
pip install peft>=0.7.0
```

---

## 6. HuggingFace 配置

### 6.1 创建缓存目录

```bash
mkdir -p /root/autodl-tmp/hf_cache
```

### 6.2 设置环境变量

```bash
# 国内用户使用镜像站 (推荐)
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/root/autodl-tmp/hf_cache"

# 如果你的网络可以直接访问 HuggingFace:
# export HF_ENDPOINT="https://huggingface.co"
```

### 6.3 写入 bashrc (持久化)

```bash
cat >> ~/.bashrc << 'EOF'

# HuggingFace 环境变量
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_TOKEN=""  # 如需访问私有模型则填写

EOF

source ~/.bashrc
```

### 6.4 验证 HuggingFace 连接

```bash
python3 -c "
from huggingface_hub import hf_hub_url
url = hf_hub_url('openai/whisper-small', 'config.json')
print(f'Model URL: {url}')
"
```

---

## 7. AISHELL 数据集配置

### 7.1 获取数据集

AISHELL-1 数据集需要从官网申请下载: **http://www.aishelltech.com/aishell_1**

1. 注册账号: https://www.aishelltech.com/Register
2. 登录后申请下载 AISHELL-1
3. 下载文件: `data_aishell.tgz` (~15GB)

### 7.2 数据集目录结构

```
/root/autodl-tmp/asr-aishell/data/
├── transcript/
│   └── aishell_transcript_v0.8.txt   # 标注文件
└── wav/
    ├── train/
    │   ├── S0002/
    │   │   ├── BAC009S0002W0122.wav
    │   │   ├── BAC009S0002W0123.wav
    │   │   └── ...
    │   ├── S0003/
    │   └── ...
    ├── dev/
    │   └── ...
    └── test/
        └── ...
```

### 7.3 解压数据集

```bash
# 创建目录
mkdir -p /root/autodl-tmp/asr-aishell/data/{transcript,wav}

# 解压主文件
tar -xzvf data_aishell.tgz -C /root/autodl-tmp/asr-aishell/data/

# 解压各说话人的 WAV 文件
cd /root/autodl-tmp/asr-aishell/data/wav/
for f in train/*.tar.gz; do
    tar -xzf "$f" -C train/
done
for f in dev/*.tar.gz; do
    tar -xzf "$f" -C dev/
done
for f in test/*.tar.gz; do
    tar -xzf "$f" -C test/
done
```

### 7.4 数据准备 (脚本自动处理)

脚本 `compare_small_large.py` 会自动:
1. 读取 `transcript/aishell_transcript_v0.8.txt`
2. 递归扫描 `wav/` 目录下的所有 `.wav` 文件
3. 按 80%/10%/10% 比例分割为 train/val/test
4. 缓存到 `HF_HOME/aishell_raw/` 目录

### 7.5 设置数据目录环境变量

```bash
export AISHELL_DATA_DIR="/root/autodl-tmp/asr-aishell/data"
```

---

## 8. 模型下载

### 8.1 使用 Python 脚本下载

```bash
# 下载 Small 模型 (~900MB)
python download_model.py openai/whisper-small

# 下载 Large 模型 (~6GB)
python download_model.py openai/whisper-large
```

### 8.2 使用 Shell 脚本下载

```bash
chmod +x download_large_model.sh
bash download_large_model.sh
```

### 8.3 手动下载 (从 HuggingFace)

```bash
# Small 模型
huggingface-cli download openai/whisper-small --local-dir /root/autodl-tmp/whisper-small-local

# Large 模型
huggingface-cli download openai/whisper-large --local-dir /root/autodl-tmp/hf_cache/models--openai--whisper-large
```

---

## 9. 环境变量配置

### 9.1 完整环境变量列表

将以下内容追加到 `~/.bashrc`:

```bash
# ===== Whisper 对比训练项目环境变量 =====

# HuggingFace 配置
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/root/autodl-tmp/hf_cache"

# 数据集路径
export AISHELL_DATA_DIR="/root/autodl-tmp/asr-aishell/data"

# 输出目录
export OUTPUT_BASE="/root/autodl-tmp"

# 项目目录
export PROJECT_DIR="/root/whisper-comparison"

# CUDA 配置
export CUDA_VISIBLE_DEVICES="0"
export CUDA_LAUNCH_BLOCKING="0"

# 内存优化
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512"
```

### 9.2 使环境变量生效

```bash
source ~/.bashrc
```

### 9.3 验证环境变量

```bash
echo "HF_ENDPOINT=$HF_ENDPOINT"
echo "HF_HOME=$HF_HOME"
echo "AISHELL_DATA_DIR=$AISHELL_DATA_DIR"
echo "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
```

---

## 10. 运行训练

### 10.1 快速验证模式 (100步)

建议首次运行时使用验证模式，检查环境是否正确:

```bash
cd /root/whisper-comparison

# 激活虚拟环境
source .venv/bin/activate

# 快速验证 Small 模型 (~5分钟)
python compare_small_large.py --models small --verify

# 快速验证 Large 模型 (~10分钟)
python compare_small_large.py --models large --verify
```

### 10.2 完整训练

```bash
# 训练 Small 模型 (~4小时)
python compare_small_large.py --models small

# 训练 Large 模型
python compare_small_large.py --models large

# 同时训练 Small + Large (顺序执行)
python compare_small_large.py --models small large
```

### 10.3 指定数据目录

```bash
python compare_small_large.py \
    --models small large \
    --data_dir /path/to/aishell/data
```

### 10.4 后台运行 (使用 nohup)

```bash
nohup python compare_small_large.py --models small large > training.log 2>&1 &

# 查看日志
tail -f training.log
```

### 10.5 使用 tmux/screen (推荐)

```bash
# 创建 tmux 会话
tmux new -s whisper

# 运行训练
python compare_small_large.py --models small large

# 分离会话: Ctrl+B, D
# 重新连接: tmux attach -t whisper
```

---

## 11. 常见问题解决

### 11.1 CUDA Out of Memory

**症状**: `RuntimeError: CUDA out of memory`

**解决方案**:

```bash
# 1. 减少 batch size (修改 compare_small_large.py 中的 batch_size 变量)

# 2. 设置内存优化环境变量
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512"

# 3. 清理 GPU 缓存
python3 -c "import torch; torch.cuda.empty_cache()"

# 4. 对于 Large 模型，确保启用了 8-bit 量化 (脚本默认已启用)
```

### 11.2 模型下载失败 / 连接超时

**症状**: `requests.exceptions.ConnectionError` 或下载缓慢

**解决方案**:

```bash
# 方法1: 确认使用了国内镜像
export HF_ENDPOINT="https://hf-mirror.com"

# 方法2: 设置代理
export HTTP_PROXY="http://your-proxy:port"
export HTTPS_PROXY="http://your-proxy:port"

# 方法3: 手动下载模型文件
# 使用 download_large_model.sh 脚本
bash download_large_model.sh
```

### 11.3 bitsandbytes 不支持当前 CUDA 版本

**症状**: `CUDA_SETUP: ERROR: libbitsandbytes_cuda*.so not found`

**解决方案**:

```bash
# 升级到最新版
pip install --upgrade bitsandbytes

# 或从源码编译
pip install git+https://github.com/TimDettmers/bitsandbytes.git

# 或使用预编译的 wheels
pip install bitsandbytes --extra-index-url https://jllllll.github.io/bitsandbytes-windows-webui
```

### 11.4 找不到 CUDA 设备

**症状**: `model = model.to("cuda")` 报错

**解决方案**:

```bash
# 检查 CUDA 是否可用
python3 -c "import torch; print(torch.cuda.is_available())"

# 如果返回 False，重新安装 PyTorch CUDA 版本
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 11.5 AISHELL 数据集路径不对

**症状**: `FileNotFoundError: [Errno 2] No such file or directory: '...transcript/aishell_transcript_v0.8.txt'`

**解决方案**:

```bash
# 确认目录结构
ls -la /root/autodl-tmp/asr-aishell/data/transcript/
ls -la /root/autodl-tmp/asr-aishell/data/wav/

# 设置正确的环境变量
export AISHELL_DATA_DIR="$(pwd)/data"  # 如果数据在项目内

# 或直接指定路径
python compare_small_large.py --data_dir /correct/path/to/aishell/data
```

### 11.6 libsndfile 或 sox 缺失

**症状**: `OSError: sndfile library not found` 或音频加载失败

**解决方案**:

```bash
# Ubuntu/Debian
sudo apt install -y libsndfile1 libsndfile1-dev

# 安装 sox (可选，用于音频转换)
sudo apt install -y sox libsox-fmt-all

# 如果通过 pip 安装
pip install soundfile --force-reinstall
```

### 11.7 磁盘空间不足

**症状**: `OSError: [Errno 28] No space left on device`

**解决方案**:

```bash
# 检查磁盘空间
df -h

# 清理 HuggingFace 缓存
rm -rf /root/autodl-tmp/hf_cache/models--openai--whisper-large/blobs/

# 清理旧的训练输出
rm -rf /root/autodl-tmp/aishell-output-*

# 确保有足够空间:
# - AISHELL 数据集: ~20GB
# - Models: small ~2GB, large ~6GB
# - 处理后的数据集缓存: ~5GB
# - 训练输出: ~5GB
# 建议至少预留 100GB
```

---

## 12. 一键安装脚本

以下脚本可以一键完成所有配置 (在 Ubuntu 22.04 上测试通过):

```bash
#!/bin/bash
# setup_all.sh - Whisper 对比训练项目一键配置脚本

set -e

echo "========================================"
echo "Whisper 对比训练环境配置"
echo "========================================"

# 1. 系统依赖
echo "[1/6] 安装系统依赖..."
sudo apt update
sudo apt install -y build-essential cmake git curl wget \
    libsndfile1-dev ffmpeg sox python3-dev python3-pip

# 2. Python 虚拟环境
echo "[2/6] 配置 Python 环境..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 3. PyTorch CUDA
echo "[3/6] 安装 PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. 项目依赖
echo "[4/6] 安装项目依赖..."
pip install -r requirements.txt

# 5. 环境变量
echo "[5/6] 配置环境变量..."
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/root/autodl-tmp/hf_cache"
mkdir -p "$HF_HOME"

# 6. 验证
echo "[6/6] 验证安装..."
python3 -c "
import torch; import transformers; import datasets; import evaluate
print(f'PyTorch: {torch.__version__}')
print(f'Transformers: {transformers.__version__}')
print(f'Datasets: {datasets.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
"

echo "========================================"
echo "环境配置完成!"
echo "========================================"
echo "下一步:"
echo "  1. 下载 AISHELL 数据集到 data/ 目录"
echo "  2. 运行: python download_model.py openai/whisper-small"
echo "  3. 运行: python compare_small_large.py --models small --verify"
```

---

## 13. 项目产出

训练完成后，项目会生成以下文件:

```
whisper-comparison/
├── wer_cer_comparison.png          # WER/CER 对比柱状图
├── training_time_comparison.png    # 训练时间对比图
├── COMPARISON_REPORT.md            # 对比报告 (Markdown)
├── comparison_results.json         # 对比结果 (JSON)
└── ...                             # 其他项目文件
```

输出模型保存在:
```
/root/autodl-tmp/aishell-output-{model_size}/final/
├── config.json
├── pytorch_model.bin
├── tokenizer.json
├── tokenizer_config.json
└── ...
```

---

> **最后更新**: 2026-06-05
>
> **测试环境**: Ubuntu 22.04 LTS, NVIDIA RTX 4090 (24GB), CUDA 12.1, PyTorch 2.1.0
