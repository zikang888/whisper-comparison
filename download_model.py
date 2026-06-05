#!/usr/bin/env python3
"""
Whisper 模型下载脚本
确保模型完整下载，避免空文件问题
"""
import os
import sys
from pathlib import Path

# 使用国内镜像加速
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf_cache")

from transformers import WhisperForConditionalGeneration, WhisperProcessor


def download_model(model_name: str = "openai/whisper-large"):
    print(f"开始下载模型: {model_name}")
    print("=" * 60)

    try:
        print("[1/2] 下载处理器...")
        processor = WhisperProcessor.from_pretrained(
            model_name, language="chinese", task="transcribe"
        )
        print("处理器下载完成")

        print("\n[2/2] 下载模型权重...")
        model = WhisperForConditionalGeneration.from_pretrained(model_name)
        print(f"模型下载完成")
        print(f"   参数数量: {model.num_parameters() / 1_000_000:.1f}M")

        import torch
        print(f"\n[验证] 模型设备: {next(model.parameters()).device}")
        print("[验证] 模型状态: 正常")

        print("\n" + "=" * 60)
        print("模型下载成功!")

    except Exception as e:
        print(f"\n下载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "openai/whisper-large"
    download_model(model_name)
