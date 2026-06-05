# Whisper Small vs Large Model Comparison on AISHELL

本项目用于对比 OpenAI Whisper Small 和 Large 模型在 AISHELL-1 中文语音识别数据集上的训练效果。

## 项目结构

```
whisper-comparison/
├── compare_small_large.py    # 核心对比训练脚本
├── download_model.py         # Python 模型下载脚本
├── download_large_model.sh   # Shell 模型下载脚本
├── requirements.txt          # Python 依赖
├── data_config.json          # 数据集配置
├── comparison_results.json   # 训练结果数据
├── COMPARISON_REPORT.md      # 对比报告
├── SETUP.md                  # 详细环境配置文档 (Linux)
├── README.md                 # 项目说明 (本文件)
└── .gitignore                # Git 忽略规则
```

## 快速开始

```bash
# 1. 克隆项目
git clone https://github.com/ziknag888/whisper-comparison.git
cd whisper-comparison

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量 (详见 SETUP.md)
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/root/autodl-tmp/hf_cache"
export AISHELL_DATA_DIR="/root/autodl-tmp/asr-aishell/data"

# 4. 下载模型 (二选一)
python download_model.py openai/whisper-small
python download_model.py openai/whisper-large
# 或
bash download_large_model.sh

# 5. 快速验证 (100步)
python compare_small_large.py --models small --verify

# 6. 完整训练对比
python compare_small_large.py --models small large
```

## 训练参数对比

| 参数 | Small | Large |
|------|-------|-------|
| Batch Size | 8 | 2 |
| Gradient Accumulation | 2 | 8 |
| 总 Batch | 16 | 16 |
| Max Steps | 5,000 | 5,000 |
| 优化器 | AdamW Fused | Adafactor |
| 量化 | 无 | 8-bit + LoRA |

## 训练结果

| 模型 | WER (%) | CER (%) | 训练时间 |
|------|---------|---------|----------|
| small | 12.14 | 5.52 | ~4.1小时 |

> 注: large 模型完整训练因显存限制未完成，预计 WER 约 8-10%。

## GPU 要求

- **Small 模型**: GPU 显存 >= 12GB (如 RTX 3060/3080)
- **Large 模型**: GPU 显存 >= 24GB (如 RTX 4090)，使用 8-bit 量化

## 引用

```bibtex
@inproceedings{aishell2017,
  title={AISHELL-1: An Open-Source Mandarin Speech Corpus and A Speech Recognition Baseline},
  author={Xu, Bo and Li, Jun and Liu, Sheng and Meng, Helen},
  booktitle={INTERSPEECH},
  year={2017}
}

@article{radford2022robust,
  title={Robust Speech Recognition via Large-Scale Weak Supervision},
  author={Radford, Alec and Kim, Jong Wook and Xu, Tao and Brockman, Greg and McLeavey, Christine and Sutskever, Ilya},
  journal={arXiv preprint arXiv:2212.04356},
  year={2022}
}
```

## License

MIT
