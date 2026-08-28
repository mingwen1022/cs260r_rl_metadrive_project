# Eval Commands

本文件只整理两类命令：

- `scripts/` 包装版：会保存原始日志并追加 CSV 结果，适合正式留档。
- `eval_local.py` 直跑版：不写 CSV，适合你自己快速看 render、看对战感觉。

## 基础规则

- `single` 模式只会使用 `--agent-dirs` 里的第一个 agent。
- `single` 模式的对手要用 `--opponent-policy` 指定，比如 `still`。
- `versus` 模式要在 `--agent-dirs` 里传两个 agent 目录。
- 常用地图：
  - `circuit`
  - `hairpin`

## 变量模板

把下面这些先按需要替换：

```bash
AGENT=agents/agent_xxx
OLD_STABLE=agents/agent_000000000_20260315_025551_basicrunbest
BASELINE=agents/baseline_agent
CSV=output/eval/mlp_result.csv
LOGDIR=output/eval/logs
```

## 1. 直跑版 `eval_local.py`

### 1.1 单跑 still

```bash
python eval_local.py --agent-dirs "$AGENT" --mode single --opponent-policy still --num-agents 2 --num-episodes 20 --map circuit
```

```bash
python eval_local.py --agent-dirs "$AGENT" --mode single --opponent-policy still --num-agents 2 --num-episodes 20 --map hairpin
```

### 1.2 单跑 still + render

```bash
python eval_local.py --agent-dirs "$AGENT" --mode single --opponent-policy still --num-agents 2 --num-episodes 20 --map circuit --render
```

```bash
python eval_local.py --agent-dirs "$AGENT" --mode single --opponent-policy still --num-agents 2 --num-episodes 20 --map hairpin --render
```

### 1.3 对战 baseline

```bash
python eval_local.py --agent-dirs "$AGENT" "$BASELINE" --mode versus --num-episodes 20 --map circuit
```

```bash
python eval_local.py --agent-dirs "$AGENT" "$BASELINE" --mode versus --num-episodes 20 --map hairpin
```

### 1.4 对战固定老版本稳定 agent

```bash
python eval_local.py --agent-dirs "$AGENT" "$OLD_STABLE" --mode versus --num-episodes 20 --map circuit
```

```bash
python eval_local.py --agent-dirs "$AGENT" "$OLD_STABLE" --mode versus --num-episodes 20 --map hairpin
```

### 1.5 看 render 的固定对战

```bash
python eval_local.py --agent-dirs "$AGENT" "$OLD_STABLE" --mode versus --num-episodes 10 --map hairpin --render
```

```bash
python eval_local.py --agent-dirs "$AGENT" "$BASELINE" --mode versus --num-episodes 10 --map circuit --render
```

## 2. 记录版 `scripts/run_eval_and_record.py`

这些命令会：

- 跑 `eval_local.py`
- 保存原始 log 到 `output/eval/logs`
- 追加一行结果到 `output/eval/mlp_result.csv`

### 2.1 单跑 still

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" \
  --mode single \
  --opponent-policy still \
  --num-agents 2 \
  --num-episodes 50 \
  --map circuit \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label agent_single_still_circuit
```

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" \
  --mode single \
  --opponent-policy still \
  --num-agents 2 \
  --num-episodes 50 \
  --map hairpin \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label agent_single_still_hairpin
```

### 2.2 对战 baseline

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" "$BASELINE" \
  --mode versus \
  --num-episodes 50 \
  --map circuit \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label agent_vs_baseline_circuit
```

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" "$BASELINE" \
  --mode versus \
  --num-episodes 50 \
  --map hairpin \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label agent_vs_baseline_hairpin
```

### 2.3 对战固定老版本稳定 agent

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" "$OLD_STABLE" \
  --mode versus \
  --num-episodes 50 \
  --map circuit \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label agent_vs_oldstable_circuit
```

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" "$OLD_STABLE" \
  --mode versus \
  --num-episodes 50 \
  --map hairpin \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label agent_vs_oldstable_hairpin
```

## 3. 批量版 `scripts/run_eval_batch.py`

如果你已经有一套固定评测模板，可以直接批跑：

```bash
python scripts/run_eval_batch.py --config configs/eval_default.yaml --agent "$AGENT"
```

指定 episodes：

```bash
python scripts/run_eval_batch.py --config configs/eval_default.yaml --agent "$AGENT" --num-episodes 20
```

覆盖 baseline：

```bash
python scripts/run_eval_batch.py --config configs/eval_default.yaml --agent "$AGENT" --baseline "$OLD_STABLE"
```

## 4. 你现在最常用的一组

### 快速自己看，不记 CSV

```bash
python eval_local.py --agent-dirs "$AGENT" "$OLD_STABLE" --mode versus --num-episodes 20 --map hairpin --render
```

```bash
python eval_local.py --agent-dirs "$AGENT" "$BASELINE" --mode versus --num-episodes 20 --map circuit --render
```

### 正式留档

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" \
  --mode single \
  --opponent-policy still \
  --num-agents 2 \
  --num-episodes 50 \
  --map circuit \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label current_single_still_circuit
```

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" "$OLD_STABLE" \
  --mode versus \
  --num-episodes 50 \
  --map hairpin \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label current_vs_oldstable_hairpin
```

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs "$AGENT" "$BASELINE" \
  --mode versus \
  --num-episodes 50 \
  --map circuit \
  --csv-path "$CSV" \
  --log-dir "$LOGDIR" \
  --label current_vs_baseline_circuit
```
