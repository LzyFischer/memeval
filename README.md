# memeval — LoCoMo / Mem0 / A-Mem / LightMem / SimpleMem 的轻量复现

这是一套轻量复现。五个方法都在同一个进程里重写，不依赖原 repo 的 Qdrant、LanceDB 或 SGLang，只需要一个 vLLM 的 OpenAI 兼容端口。prompt 全部从原 repo 源码中直接抽取，放在 `prompts/` 下，每个文件头都注明了来源 commit。

## 安装

```bash
pip install -r requirements.txt        # vllm 也可以装在另一个 env，只要 `vllm` 命令在 PATH 里
python -c "import nltk; nltk.download('punkt_tab')"   # BLEU 分词（可选，缺失时退回正则分词）
```
`data/locomo10.json` 已包含在包里。

LLM judge 默认使用 Tinker 上的 DeepSeek，需要填写 `configs/judge.json`：
```json
{"base_url": "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
 "api_key": "YOUR_TINKER_API_KEY", "model": "deepseek-ai/DeepSeek-V3.1", ...}
```
把 `api_key` 换成你的 key，也可以不改文件，直接 `export TINKER_API_KEY=...`（环境变量只在文件里还是占位符时生效）。`model` 请换成你账号在 Tinker 上可用的 DeepSeek 模型名。`configs/judge.json` 已写进 `.gitignore`，另有一份不含 key 的 `configs/judge.example.json` 可以提交到仓库。

## 运行

```bash
# 单个方法：依次跑两个模型，每个模型启动 vLLM -> 跑 -> 关闭
bash scripts/run_mem0.sh

# 只跑某个 split 的 test 部分
python make_split.py --mode conv --test 3 --seed 0          # -> splits/conv_t3_seed0.json
SPLIT_FILE=splits/conv_t3_seed0.json SPLIT=test bash scripts/run_lightmem.sh

# 复用已经在跑的 vLLM（不启动也不关闭）
START_VLLM=0 STOP_VLLM=0 MODELS=Qwen/Qwen3-8B bash scripts/run_amem.sh

# 每个模型只启动一次 vLLM，把所有方法都跑一遍
SPLIT_FILE=splits/conv_t3_seed0.json bash scripts/run_all.sh
```

脚本 `run_{locomo,mem0,amem,lightmem,simplemem}.sh` 都通过环境变量配置：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MODELS` | `Qwen/Qwen3-8B google/gemma-3-4b-it` | 依次跑的模型 |
| `START_VLLM` / `STOP_VLLM` | `1` / `1` | 是否启动 / 关闭 vLLM |
| `GPU`, `PORT`, `GPU_UTIL`, `MAX_LEN` | `0`, `8000`, `0.80`, `32768` | GPU_UTIL=0.8 是为了在 A100-80G 上给 embedder 和 LLMLingua-2 留出显存 |
| `SPLIT_FILE`, `SPLIT` | 空, `test` | SPLIT_FILE 为空时跑全部 10 段对话 |
| `CATEGORIES` | `1,2,3,4` | 与 mem0、LightMem、A-Mem 主表的口径一致；加上 5 就会包含 adversarial |
| `JUDGE` | `tinker` | `tinker`（按 `JUDGE_CONFIG` 调 Tinker 上的 DeepSeek）/ `self`（用被测模型当 judge）/ `none`（只算 F1 和 BLEU-1） |
| `JUDGE_CONFIG` | `configs/judge.json` | judge 的 endpoint、key、模型和并发数 |
| `METHOD_OPTS` | 空 | 覆盖方法的超参，例如 `"top_k=10"`、`"compress=false"` |
| `VLLM_EXTRA_ARGS` | 空 | 追加给 `vllm serve` 的参数 |

脚本额外的命令行参数会原样传给 `run.py`，例如 `--rebuild`（忽略记忆缓存）或 `--limit_convs 1`（调试时只跑一段对话）。

## 评测指标

所有方法都会计算 F1（LoCoMo 原版实现）和 BLEU-1（mem0 的实现），并按四种 query type 分别汇总：Multihop、Temporal、OpenDomain、SingleHop，另外给出 Overall。LoCoMo 原始 category 的对应关系是 1=Multihop、2=Temporal、3=OpenDomain、4=SingleHop，和 mem0、A-Mem、LightMem 论文一致，定义在 `evaluate.py` 的 `CATEGORY_NAMES` 里。

LLM judge 作为单独的一轮在答题结束后执行：
- F1 和 BLEU-1 在答题时就算好；judge 在答题全部结束后统一跑，并发数受 `max_concurrency` 限制（Tinker 的 OpenAI 兼容接口目前是 beta，吞吐有限）。
- judge 调用失败的记录会留成 `null`，不会被当成错误计入。之后运行 `python judge.py <predictions.jsonl>` 可以只补跑缺失的部分，不需要 GPU。
- 如果想先跑完所有方法再统一 judge，可以设 `JUDGE=none`，最后运行 `python judge.py "outputs/*/*/*/predictions.jsonl"`。

## 汇总所有结果

```bash
python aggregate.py --split conv_t3_seed0-test --tsv results.tsv --md results.md
```
输出的表格中，行是 模型×方法，列是 四种 query type×(F1, B1, J)，再加 Overall。TSV 可以直接粘贴到 Excel。

## Split 格式

```json
{"train": ["conv-26", ...], "test": ["conv-30", {"sample_id": "conv-41", "qa_idx": [0, 5, 9]}]}
```
列表元素可以是整段对话（字符串），也可以是指定 QA 下标的对象。直接给一个裸 list 也可以，会被当作所请求的那个 split。

记忆总是用整段对话来构建，缓存在 `outputs/<method>/<model>/memory_<cfg>/`，所以不同 split 之间可以共享。评测只针对所选 split 中的问题。`make_split.py` 支持三种模式：`conv`（按对话划分）、`qa`（按 category 分层的 QA 级划分）和 `kfold`。

## 日志

脚本以 `python -u` 运行，并设置了 `PYTHONUNBUFFERED=1`，所以即使经过 `tee` 输出也是实时的。每一行日志都带时间戳。

- **run 日志**：`logs/<method>_<model>.log`，用 `tail -f` 实时查看。
- **build 进度**：每 `LOG_INTERVAL` 秒（默认 30）打印一行，格式是 `[方法][对话] 阶段 i/n (%)`，后面附带当前的记忆条数或演化次数等信息。LightMem 分三个阶段报告：compress+segment、extract、update。
- **答题进度**：全局的 `[answer] i/N`，附带 running F1、q/min 和 ETA。
- **judge 进度**：`[judge] i/N`，附带 running J 和失败数。
- **vLLM 日志**：单独写在 `logs/vllm_<model>.log`。

## 输出

`outputs/<method>/<model>/<split>_<cfg>/` 下有以下文件：
- `predictions.jsonl`：每行一题，包含检索到的 context 和 f1/bleu1/judge，支持断点续跑。
- `summary.json`：分 category 的汇总，以及各阶段的 token 用量（build/answer/judge）。
- `config.json`：本次运行的配置。

如果只想重新汇总已有结果，运行 `python evaluate.py <predictions.jsonl>`。`summary.json` 里还记录了用的是哪个 judge 模型，以及 judge 的 token 用量。

## 各方法的实现要点与简化

| 方法 | 来源 | 与原实现的差异 |
|---|---|---|
| LoCoMo full-context | `task_eval/gpt_utils.py` | 上下文拼接与原版一致；超过 `max_context_tokens=28000` 时丢弃较晚的 session（原版行为） |
| Mem0 | mem0 v0.1.118 `_add_to_vector_store` 与 `evaluation/` | 用 numpy 向量库代替 Qdrant；embedding 用 MiniLM 代替 OpenAI embedding；fact prompt 里的 "Today's date" 保持原版的 `datetime.now()` |
| A-Mem | WujiangXu/A-mem `memory_layer.py` 与 `test_advanced.py` | 逻辑基本一致，使用 vLLM 的 json_schema structured output |
| LightMem | `experiments/locomo` 下的配置 | topic 分段只保留 embedding 相似度的 fine boundary，去掉了 LLMLingua attention 的 coarse boundary；不包含 StructMem 的 summary |
| SimpleMem | `simplemem/core` 与 `test_locomo10.py` | 用 rank_bm25 加 Porter stemmer 代替 LanceDB/Tantivy FTS；结构化检索用 Python 过滤（条件间为 AND，与原版 WHERE 子句一致）；category 5 使用 LoCoMo 的选项式问法，而不是它的专用 cat-5 prompt |

category 5（adversarial）的处理：A-Mem 使用它自己的选项 prompt；其他方法由 `run.py` 按 LoCoMo 原版的 `(a)/(b)` 选项改写问题，并对单字母回答做 `get_cat_5_answer` 映射。

模型相关的处理：
- Qwen3 通过 `chat_template_kwargs.enable_thinking=False` 关闭 thinking，输出中残留的 `<think>` 块会被去掉。
- mem0 和 LightMem 原版的回答步骤只发一条 system 消息，Gemma-3 的 chat template 不支持这种情况，这时会自动改为 user 消息。

默认超参都沿用各原 repo 的设置：mem0 每个 speaker top_k=30；A-Mem k=10、evo_threshold=100；LightMem 压缩率 0.6、两个 buffer 各 512 token、更新阈值 0.9、检索 top-60；SimpleMem window 40/overlap 2、语义/BM25/结构化分别取 25/5/5、reflection 2 轮。
