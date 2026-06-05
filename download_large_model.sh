#!/bin/bash
# Whisper Large 模型下载脚本
# 使用国内镜像加速下载

set -e

HF_MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
MODEL_DIR="${HF_HOME:-/root/autodl-tmp/hf_cache}/models--openai--whisper-large/snapshots"

echo "Downloading Whisper Large model files..."
echo "Mirror: $HF_MIRROR"

FILES=(
    "config.json"
    "generation_config.json"
    "pytorch_model.bin"
    "special_tokens_map.json"
    "tokenizer.json"
    "tokenizer_config.json"
    "vocabulary.json"
    "preprocessor_config.json"
)

# 获取最新 snapshot 目录
SNAPSHOT=$(curl -s "$HF_MIRROR/api/models/openai/whisper-large" | python3 -c "import sys,json; print(json.load(sys.stdin).get('sha','main'))" 2>/dev/null || echo "main")

if [ "$SNAPSHOT" = "main" ]; then
    MODEL_PATH="$MODEL_DIR/../../"
else
    MODEL_PATH="$MODEL_DIR/$SNAPSHOT"
fi

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

for file in "${FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo "Downloading $file..."
        wget -q --show-progress "$HF_MIRROR/openai/whisper-large/resolve/main/$file" -O "$file"
    else
        echo "Skipping $file (already exists)"
    fi
done

echo "Model download complete!"
