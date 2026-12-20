# Qwen3-4B Text-to-SQL: QLoRA Fine-Tuning

Fine-tuning [Qwen3-4B-Instruct-2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507) to turn natural-language questions into SQL, using 4-bit QLoRA with [Unsloth](https://github.com/unslothai/unsloth) and Hugging Face TRL. The whole pipeline (baseline evaluation, training, and re-evaluation) runs on a single free Kaggle T4 GPU in about 15 minutes of training.

## Results

Evaluated on 200 held-out examples that never appear in training or validation:

| Model | Exact match | Valid SQL |
|---|---|---|
| Base Qwen3-4B-Instruct (no fine-tuning) | 50.0% | 96.5% |
| After 30 training steps | 61.0% | 97.0% |
| **After 300 training steps (final)** | **75.0%** | **99.0%** |

- **Exact match**: the predicted query equals the reference query after normalization (case, whitespace, trailing semicolon and quote style are ignored).
- **Valid SQL**: the predicted query executes without error against the example's `CREATE TABLE` schema in an in-memory SQLite database. This checks that the SQL runs, not that it returns the right rows.
- Training loss fell from 1.64 to about 0.04. Validation loss kept decreasing at each checkpoint (0.049 at step 100, 0.039 at step 200, 0.035 at step 300), with no sign of overfitting.
- With 200 test examples the scores carry roughly ±3 points of sampling noise.

## Method

| | |
|---|---|
| Base model | `unsloth/Qwen3-4B-Instruct-2507`, loaded in 4-bit |
| Technique | QLoRA: LoRA adapters on a frozen 4-bit base model |
| Adapters | rank 16, alpha 16, dropout 0, on all attention and MLP projections (`q/k/v/o/gate/up/down_proj`) |
| Trainable parameters | 33.0M of 4.06B (0.81%) |
| Dataset | [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) (78,577 rows of question, schema, SQL) |
| Splits (seed 42) | 500 test (first 200 evaluated), 500 validation, 10,000 train pool |
| Training | 300 steps, effective batch size 16 (8 x 2 gradient accumulation), about 4,800 examples seen |
| Optimizer | AdamW 8-bit, learning rate 2e-4, linear decay, 20 warmup steps, fp16 |
| Loss masking | Loss computed on the assistant response only (`train_on_responses_only`), not on the schema or question |
| Hardware | 1x Tesla T4 (Kaggle), 836 s training time |

The prompt gives the model a system instruction, the table schema and the question, and expects SQL only.

## What changed after fine-tuning

The base model already writes runnable SQL most of the time (96.5% valid), so the gain is mostly in getting the *right* query in the dataset's style: picking the correct column, aggregation and literal values.

Example from the test set:

```
Q:      When Essendon played away; where did they play?
GOLD:   SELECT venue FROM table_name_50 WHERE away_team = "essendon"
BEFORE: SELECT venue FROM table_name_50 WHERE away_team = 'Essendon';
AFTER:  SELECT venue FROM table_name_50 WHERE away_team = "essendon"
```

## Limitations

- **Exact match is strict.** Some predictions that count as wrong may still be valid, equivalent SQL.
- **Valid SQL is not correct SQL.** It only confirms the query executes. There is no execution-result comparison against the reference query.
- **Remaining errors are real**, for example the wrong aggregate (`AVG(points)` instead of `SUM(points)`), an unquoted number where the reference quotes it (`week = 4` vs `week = "4"`), and invented literal values (`"scotland"` for a question that said "Sco").
- Only 300 steps (about half an epoch of the 10k training pool) were run, and the validation loss was still improving, so longer training would likely help.
- Evaluation is on 200 examples from a single dataset of simple single-table queries. It is not a benchmark of multi-table or complex SQL.
- The trained LoRA adapter is not included in this repository.

## Reproduce

1. Open `qwen3-4b-text-to-sql-qlora.ipynb` on [Kaggle](https://www.kaggle.com/) with a **GPU (T4)** accelerator and **Internet on**.
2. Run all cells. The first installs `unsloth`; the notebook pins itself to a single GPU.
3. The notebook prints the baseline score, trains, prints the final score and saves the adapter to `/kaggle/working/qwen3-4b-sql-lora`.

## Next steps

- Compare query *results* (execution accuracy) rather than query strings.
- Train longer and evaluate on a larger test set.
- Test on multi-table schemas (e.g. Spider).
- Merge and export the adapter, then serve it behind an API for use in an application.

## Tech stack

Python, PyTorch, Unsloth, Hugging Face Transformers / TRL / Datasets, SQLite, Kaggle.
