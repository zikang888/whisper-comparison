#!/usr/bin/env python3
"""
Whisper small vs large 模型对比训练脚本
- 专门针对 AISHELL 数据集
- 记录完整训练流程
- 生成详细分析报告和可视化图表
- 内存优化: 逐 split 处理 + 内存映射读取

路径配置: 通过环境变量或命令行参数设置，详见 SETUP.md
"""

import os
import sys
import json
import time
import random
import gc
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import numpy as np

# ===== 环境变量配置 =====
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
HF_HOME = os.environ.get("HF_HOME", "/root/autodl-tmp/hf_cache")
DATA_DIR = os.environ.get("AISHELL_DATA_DIR", "/root/autodl-tmp/asr-aishell/data")
OUTPUT_BASE = os.environ.get("OUTPUT_BASE", "/root/autodl-tmp")
PROJECT_DIR = os.environ.get("PROJECT_DIR", "/root/autodl-tmp/asr-aishell")

os.environ["HF_ENDPOINT"] = HF_ENDPOINT
os.environ["HF_HOME"] = HF_HOME
os.environ.pop("TRANSFORMERS_CACHE", None)

import torch
import evaluate
from datasets import Dataset, DatasetDict, Audio, load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    BitsAndBytesConfig,
    set_seed,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_ids = [torch.tensor(feature["labels"], dtype=torch.long) for feature in features]
        max_len = max(len(l) for l in label_ids)

        labels = torch.full((len(label_ids), max_len), -100, dtype=torch.long)
        for i, label in enumerate(label_ids):
            labels[i, :len(label)] = label

        batch["labels"] = labels
        return batch


def load_aishell_dataset(data_path: str = None):
    """加载 AISHELL 数据集并保存到磁盘(只存路径+文本,不加载音频)。
    返回 raw cache 目录路径,后续按 split 逐片处理。"""
    if data_path is None:
        data_path = DATA_DIR

    print(f"\n{'='*60}")
    print("LOADING AISHELL DATASET")
    print(f"{'='*60}")

    transcript_file = Path(data_path) / "transcript" / "aishell_transcript_v0.8.txt"
    wav_dir = Path(data_path) / "wav"

    print("\n[1/3] Reading transcripts...")
    transcripts = {}
    with open(transcript_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            transcripts[parts[0]] = " ".join(parts[1:])
    print(f"Found {len(transcripts)} transcripts")

    print("\n[2/3] Finding WAV files...")
    audio_files = []
    for wav_file in sorted(wav_dir.rglob("*.wav")):
        wav_id = wav_file.stem
        if wav_id in transcripts:
            audio_files.append({"audio": str(wav_file), "text": transcripts[wav_id]})
    print(f"Found {len(audio_files)} WAV files")

    print("\n[3/3] Splitting dataset and saving to disk...")
    random.seed(42)
    random.shuffle(audio_files)

    n_total = len(audio_files)
    n_train = int(n_total * 0.8)
    n_val = min(int(n_total * 0.1), 2000)
    n_test = min(int(n_total * 0.1), 2000)

    print(f"Total: {n_total}, Train: {n_train}, Val: {n_val}, Test: {n_test}")

    ds_dict = DatasetDict({
        "train": Dataset.from_list(audio_files[:n_train], split="train"),
        "validation": Dataset.from_list(audio_files[n_train:n_train+n_val], split="validation"),
        "test": Dataset.from_list(audio_files[n_train+n_val:n_train+n_val+n_test], split="test"),
    })
    ds_dict = ds_dict.cast_column("audio", Audio(sampling_rate=16000))

    raw_cache_dir = Path(HF_HOME) / "aishell_raw"
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(raw_cache_dir))
    print(f"[INFO] Raw dataset saved to {raw_cache_dir}")

    del audio_files, ds_dict, transcripts
    gc.collect()

    return str(raw_cache_dir)


def process_one_split(raw_cache_dir, split_name, prepare_batch, processed_cache_path):
    """处理单个 split: 从磁盘逐片加载 -> 映射 -> 存盘 -> 释放内存"""
    import shutil

    if processed_cache_path.exists() and (processed_cache_path / "dataset_info.json").exists():
        print(f"  [CACHE HIT] {split_name} dataset, loading...")
        return load_from_disk(str(processed_cache_path))

    print(f"  Processing {split_name} dataset...")
    if processed_cache_path.exists():
        shutil.rmtree(str(processed_cache_path), ignore_errors=True)

    raw_ds = load_from_disk(raw_cache_dir)[split_name]
    print(f"    {split_name}: {len(raw_ds)} samples loaded from disk")

    processed = raw_ds.map(
        prepare_batch,
        remove_columns=raw_ds.column_names,
        num_proc=2,
        writer_batch_size=100,
        load_from_cache_file=False,
    )
    processed.save_to_disk(str(processed_cache_path))

    del raw_ds, processed
    gc.collect()

    return load_from_disk(str(processed_cache_path))


def train_single_model(model_size: str, raw_cache_dir: str, results: dict, verify: bool = False):
    print(f"\n{'='*80}")
    print(f"TRAINING: WHISPER-{model_size.upper()}")
    print(f"{'='*80}")

    start_time = time.time()

    if model_size == "large":
        batch_size = 2
        gradient_accumulation = 8
    elif model_size == "medium":
        batch_size = 4
        gradient_accumulation = 4
    elif model_size == "small":
        batch_size = 8
        gradient_accumulation = 2
    else:
        batch_size = 8
        gradient_accumulation = 2

    if verify:
        print("[INFO] Verification mode enabled - using smaller config")
        batch_size = max(1, batch_size // 2)
        gradient_accumulation = max(1, gradient_accumulation // 4)

    print(f"\n[CONFIG] Batch: {batch_size} x {gradient_accumulation}")

    output_dir = Path(OUTPUT_BASE) / f"aishell-output-{model_size}"
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(HF_HOME) / f"aishell_processed_{model_size}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    result_file = output_dir / "evaluation_results.json"
    if result_file.exists():
        print(f"\n[INFO] Found existing results for {model_size}, loading...")
        with open(result_file, "r", encoding="utf-8") as f:
            existing_result = json.load(f)
        if "eval_wer" in existing_result:
            results[model_size] = existing_result
            return True, time.time() - start_time

    print(f"\n[1/5] Loading model and processor...")
    if model_size == "small" and Path(f"{OUTPUT_BASE}/whisper-small-local").exists():
        model_name = f"{OUTPUT_BASE}/whisper-small-local"
    else:
        model_name = f"openai/whisper-{model_size}"

    processor = WhisperProcessor.from_pretrained(
        model_name, language="chinese", task="transcribe"
    )

    use_large = model_size in ("large", "large-v2", "large-v3")

    if use_large:
        print("[INFO] Large model: 8-bit quantization + LoRA")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=["proj_out"],
        )
        model = WhisperForConditionalGeneration.from_pretrained(
            model_name, quantization_config=bnb_config, device_map="auto"
        )
        model.config.forced_decoder_ids = None
        model.config.suppress_tokens = []
        model.config.use_cache = False

        model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        _whisper_forward = model.base_model.model.forward
        _valid = {
            "input_features", "attention_mask", "decoder_input_ids",
            "decoder_attention_mask", "labels", "use_cache",
            "output_attentions", "output_hidden_states", "return_dict",
            "decoder_inputs_embeds", "head_mask", "decoder_head_mask",
            "cross_attn_head_mask", "encoder_outputs", "past_key_values",
        }

        def _patched_forward(*args, **kwargs):
            kwargs = {k: v for k, v in kwargs.items() if k in _valid}
            return _whisper_forward(*args, **kwargs)

        model.base_model.model.forward = _patched_forward
    else:
        model = WhisperForConditionalGeneration.from_pretrained(model_name)
        model.config.forced_decoder_ids = None
        model.config.suppress_tokens = []
        model.config.use_cache = False
        model = model.to("cuda")

    print(f"[INFO] Model loaded to GPU: {next(model.parameters()).device}")

    print("\n[2/5] Preparing dataset (disk-based, memory-efficient)...")
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer

    def prepare_batch(batch):
        try:
            audio = batch["audio"]
            batch["input_features"] = feature_extractor(
                audio["array"], sampling_rate=audio["sampling_rate"]
            ).input_features[0]
            batch["labels"] = tokenizer(batch["text"]).input_ids
            return batch
        except Exception as e:
            print(f"[WARNING] Skipping sample due to error: {e}")
            batch["input_features"] = np.zeros((80, 3000), dtype=np.float32)
            batch["labels"] = tokenizer("").input_ids
            return batch

    train_cache_path = cache_dir / "train"
    val_cache_path = cache_dir / "val"
    test_cache_path = cache_dir / "test"

    train_dataset = process_one_split(raw_cache_dir, "train", prepare_batch, train_cache_path)
    gc.collect()

    val_dataset = process_one_split(raw_cache_dir, "validation", prepare_batch, val_cache_path)
    gc.collect()

    test_dataset = process_one_split(raw_cache_dir, "test", prepare_batch, test_cache_path)
    gc.collect()

    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    metric_wer = evaluate.load("wer")
    metric_cer = evaluate.load("cer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = 100 * metric_wer.compute(predictions=pred_str, references=label_str)
        cer = 100 * metric_cer.compute(predictions=pred_str, references=label_str)
        return {"wer": wer, "cer": cer}

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    max_steps_val = 100 if verify else 5000
    eval_steps_val = 25 if verify else 1000
    save_steps_val = 50 if verify else (500 if use_large else 1000)
    warmup_steps_val = 10 if verify else 500

    optim_choice = "adafactor" if use_large else "adamw_torch_fused"

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=5e-5,
        warmup_steps=warmup_steps_val,
        max_steps=max_steps_val,
        fp16=True,
        eval_strategy="steps",
        eval_steps=eval_steps_val,
        save_strategy="steps",
        save_steps=save_steps_val,
        logging_steps=50,
        save_total_limit=2,
        load_best_model_at_end=False,
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=4,
        dataloader_prefetch_factor=2,
        remove_unused_columns=False,
        predict_with_generate=False,
        generation_max_length=225,
        report_to="none",
        optim=optim_choice,
        lr_scheduler_type="linear",
        weight_decay=0.01,
        max_grad_norm=1.0,
        group_by_length=False,
        dataloader_pin_memory=False,
        fp16_full_eval=False,
        eval_accumulation_steps=1,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor,
    )

    print(f"\n[3/5] Starting training...")
    trainer.train()

    print(f"\n[4/5] Saving model...")
    final_model_dir = output_dir / "final"
    trainer.save_model(str(final_model_dir))
    processor.save_pretrained(str(final_model_dir))

    print(f"\n[5/5] Evaluating on test set...")
    test_results = trainer.evaluate(eval_dataset=test_dataset)

    elapsed_time = time.time() - start_time

    print(f"\nTotal {model_size} complete! Time: {elapsed_time/60:.1f} minutes")
    print(f"   WER: {test_results.get('eval_wer', 0):.2f}%, CER: {test_results.get('eval_cer', 0):.2f}%")

    test_results["training_time_minutes"] = elapsed_time / 60
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)

    results[model_size] = test_results

    return True, elapsed_time


def generate_visualizations_and_report(results: dict, output_path: Path):
    print(f"\n{'='*80}")
    print("GENERATING REPORT & VISUALIZATIONS")
    print(f"{'='*80}")

    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt

        models = sorted(results.keys())
        wers = [results[m].get('eval_wer', 0) for m in models]
        cers = [results[m].get('eval_cer', 0) for m in models]

        colors_wer = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0']
        colors_cer = ['#FF9800', '#f44336', '#E91E63', '#00BCD4']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        bars1 = ax1.bar(models, wers, color=colors_wer[:len(models)])
        ax1.set_ylabel('WER (%)', fontsize=12)
        ax1.set_title('WER Comparison', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', linestyle='--', alpha=0.7)
        for bar, wer in zip(bars1, wers):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                     f'{wer:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

        bars2 = ax2.bar(models, cers, color=colors_cer[:len(models)])
        ax2.set_ylabel('CER (%)', fontsize=12)
        ax2.set_title('CER Comparison', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        for bar, cer in zip(bars2, cers):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                     f'{cer:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_path / 'wer_cer_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  WER/CER chart saved")

        if any('training_time_minutes' in results.get(m, {}) for m in models):
            times = [results[m].get('training_time_minutes', 0) for m in models]
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(models, times, color=colors_wer[:len(models)])
            ax.set_ylabel('Time (min)', fontsize=12)
            ax.set_title('Training Time', fontsize=14, fontweight='bold')
            ax.grid(axis='y', linestyle='--', alpha=0.7)
            for bar, t in zip(bars, times):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                        f'{t:.1f} min', ha='center', va='bottom', fontsize=11, fontweight='bold')
            plt.tight_layout()
            plt.savefig(output_path / 'training_time_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Training time chart saved")

    except ImportError as e:
        print(f"  Matplotlib not available, skipping charts: {e}")

    report = []
    report.append("# Whisper Model Comparison Report")
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    report.append("\n## 1. Configuration")
    report.append("- Dataset: AISHELL-1")
    report.append("- Train samples: ~113,280")
    report.append("- Val samples: 2,000")
    report.append("- Test samples: 2,000")
    report.append("- Max steps: 5,000")
    report.append("- Optimizer: AdamW Fused")
    report.append("- Precision: FP16")

    report.append("\n## 2. Results")
    report.append("| Model | WER (%) | CER (%) | Time (min) |")
    report.append("|-------|---------|---------|------------|")
    for model in sorted(results.keys()):
        wer = results[model].get('eval_wer', 'N/A')
        cer = results[model].get('eval_cer', 'N/A')
        t = results[model].get('training_time_minutes', 'N/A')
        if isinstance(wer, float):
            report.append(f"| {model} | {wer:.2f} | {cer:.2f} | {t if isinstance(t, str) else f'{t:.1f}'} |")

    report.append("\n## 3. Summary")
    if len(results) >= 2:
        models_sorted = sorted(results.keys())
        best_model = min(models_sorted, key=lambda m: results[m].get('eval_wer', 999))
        report.append(f"- Best WER: {best_model}")

    report_text = "\n".join(report)

    with open(output_path / "COMPARISON_REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_text)
    with open(output_path / "comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"  Report saved to COMPARISON_REPORT.md")


def main():
    print("="*80)
    print("WHISPER SMALL vs LARGE COMPARISON TRAINING")
    print("="*80)

    parser = argparse.ArgumentParser(
        description="Whisper small vs large model comparison on AISHELL dataset"
    )
    parser.add_argument(
        "--models", type=str, nargs="+", default=["small", "large"],
        help="Models to train (default: small large)"
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Quick verification mode (fewer steps)"
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help=f"AISHELL data directory (default: {DATA_DIR})"
    )
    args = parser.parse_args()

    output_path = Path(PROJECT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    results = {}

    raw_cache_dir = load_aishell_dataset(args.data_dir)

    for model_size in args.models:
        success, elapsed = train_single_model(
            model_size, raw_cache_dir, results, args.verify
        )
        if not success:
            print(f"  {model_size} training may have failed")

    if results:
        generate_visualizations_and_report(results, output_path)

    print("\n" + "="*80)
    print("ALL TASKS COMPLETE!")
    print("="*80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
