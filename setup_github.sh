#!/bin/bash
# GitHub 仓库创建和推送脚本
# 用法: bash setup_github.sh

set -e

GITHUB_USER="${GITHUB_USER:-zikang888}"
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
REPO_DIR="/root/whisper-comparison"

echo "========================================"
echo "GitHub 仓库配置与推送"
echo "========================================"

# 1. Git 初始化
cd "$REPO_DIR"

if [ ! -d .git ]; then
    echo "[1/4] 初始化 Git 仓库..."
    git init
    git config user.email "${GITHUB_USER}@github.com"
    git config user.name "${GITHUB_USER}"
else
    echo "[1/4] Git 仓库已存在"
fi

# 2. 创建 GitHub 仓库
echo "[2/4] 创建 GitHub 远程仓库..."
REPO_RESPONSE=$(curl -s -X POST \
    -H "Authorization: token ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    https://api.github.com/user/repos \
    -d "{
        \"name\": \"whisper-comparison\",
        \"description\": \"Whisper Small vs Large model comparison training on AISHELL-1 Chinese speech dataset. 完全可复现的Whisper模型对比训练项目，含详细Linux配置文档。\",
        \"private\": false
    }")

echo "GitHub 响应: $REPO_RESPONSE"

# 3. 提交代码
echo "[3/4] 提交代码..."
git add -A
git commit -m "Initial commit: Whisper Small vs Large comparison on AISHELL

- 核心对比训练脚本 compare_small_large.py
- 详细 Linux 环境配置文档 SETUP.md
- 模型下载脚本 download_model.py / download_large_model.sh
- 数据集配置 data_config.json
- 训练结果 comparison_results.json
- 对比报告 COMPARISON_REPORT.md"

# 4. 推送到 GitHub
echo "[4/4] 推送到 GitHub..."
REPO_URL="https://${GITHUB_USER}:${GITHUB_TOKEN}@github.com/${GITHUB_USER}/whisper-comparison.git"

# 检查是否已有 remote
if git remote | grep -q origin; then
    git remote set-url origin "$REPO_URL"
else
    git remote add origin "$REPO_URL"
fi

git branch -M main
git push -u origin main

echo ""
echo "========================================"
echo "完成! 仓库地址: https://github.com/${GITHUB_USER}/whisper-comparison"
echo "========================================"
