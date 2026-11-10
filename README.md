# memeval — LoCoMo 上的 Mem0 / A-Mem / LightMem / SimpleMem（官方实现）

四个记忆方法都直接调用官方代码：官方 repo 以 git submodule 的形式放在 `third_party/` 下，固定在各自论文复现所用的 commit。`methods/*.py` 只是很薄的 adapter，负责把官方的 add/search 流程接到统一的评测框架上（数据切分、F1/BLEU-1、LLM judge、断点续跑、汇总）。prompt、超参、检索和解析逻辑都是官方代码本身。所有方法共用同一个 vLLM OpenAI 兼容端口。

| 目录 | 官方 repo | commit |
|---|---|---|
| `third_party/mem0` | mem0ai/mem0（另需 `pip install mem0ai==0.1.118`） | v0.1.118 (ed5a1e9) |
| `third_party/A-mem` | WujiangXu/A-mem | 0c8039f |
| `third_party/LightMem` | zjunlp/LightMem | 8449d57 |
| `third_party/SimpleMem` | aiming-lab/SimpleMem | db80b6a |
| `third_party/locomo` | snap-research/locomo（只用作 full-context 基线和指标的来源） | 3eb6f2c |

之前的进程内重写版保留在 git 历史的第一个 commit 里（`a406a8e`）。新的输出目录名带 `official` 标记，不会和旧结果混在一起续跑。

## 安装

```bash
git clone --recursive <this repo>           # 或者 clone 之后运行 git submodule update --init --recursive
uv venv envs/memeval --python 3.11 --seed   # LightMem 要求 Python <3.12
source envs/memeval/bin/activate
uv pip install -r requirements.txt
uv pip install --no-deps -e third_party/LightMem   # 共享依赖上面已按同样版本装好；LightMem 的 pyproject 钉死了全部依赖，这里不让它再装一遍
python -c "import nltk; [nltk.download(x) for x in ('punkt', 'punkt_tab', 'wordnet')]"
```
`requirements.txt` 沿用官方 repo 自己固定的版本（SimpleMem 的 requirements.txt 和 LightMem 的 pyproject 对共享依赖的版本完全一致：openai 2.3.0、transformers 4.57.0、sentence-transformers 5.1.1、qdrant-client 1.15.1），另外加上 `mem0ai==0.1.118`。vLLM 可以装在另一个环境里，只要 `vllm` 命令在 PATH 上。`data/locomo10.json` 已经包含在 repo 里。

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
| `METHOD_OPTS` | 空 | 覆盖方法的超参，例如 `"top_k=10"`（mem0）、`"total_limit=30"`（LightMem） |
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

记忆总是用整段对话来构建，缓存在 `outputs/<method>/<model>/memory_official_<cfg>/`，所以不同 split 之间可以共享。评测只针对所选 split 中的问题。`make_split.py` 支持三种模式：`conv`（按对话划分）、`qa`（按 category 分层的 QA 级划分）和 `kfold`。

## 日志

脚本以 `python -u` 运行，并设置了 `PYTHONUNBUFFERED=1`，所以即使经过 `tee` 输出也是实时的。每一行日志都带时间戳。

- **run 日志**：`logs/<method>_<model>.log`，用 `tail -f` 实时查看。
- **build 进度**：每 `LOG_INTERVAL` 秒（默认 30）打印一行，格式是 `[方法][对话] 阶段 i/n (%)`，后面附带当前的记忆条数或演化次数等信息。LightMem 的进度由 `add_locomo.py` 自带的 logger 打印，完整日志在记忆目录下的 `lightmem_logs/`。
- **答题进度**：全局的 `[answer] i/N`，附带 running F1、q/min 和 ETA。
- **judge 进度**：`[judge] i/N`，附带 running J 和失败数。
- **vLLM 日志**：单独写在 `logs/vllm_<model>.log`。

## 输出

`outputs/<method>/<model>/<split>_official_<cfg>/` 下有以下文件（记忆库在 `outputs/<method>/<model>/memory_official_<cfg>/<sample_id>/`，里面是官方实现自己的存储：Qdrant / LanceDB / pickle，带 `DONE` 标记的才会被复用）：
- `predictions.jsonl`：每行一题，包含检索到的 context 和 f1/bleu1/judge，支持断点续跑。
- `summary.json`：分 category 的汇总，以及各阶段的 token 用量（build/answer/judge）。
- `config.json`：本次运行的配置。

如果只想重新汇总已有结果，运行 `python evaluate.py <predictions.jsonl>`。`summary.json` 里还记录了用的是哪个 judge 模型，以及 judge 的 token 用量。

## 各方法怎么接到官方代码上

| 方法 | 调用的官方代码 | adapter 做的事 / 与论文设置的差异 |
|---|---|---|
| LoCoMo full-context | `task_eval/gpt_utils.py` 的拼接逻辑和 prompt（`methods/locomo.py` 里逐行照抄，因为原脚本只支持 OpenAI 模型名和 tiktoken） | 超过 `max_context_tokens=28000` 时丢弃较晚的 session（原版行为），token 数用被测模型的 tokenizer 计算 |
| Mem0 | `evaluation/src/memzero/add.py::MemoryADD.process_conversation`、`search.py::MemorySearch.answer_question`（直接调用）；记忆库用开源 `mem0.Memory`（v0.1.118）及其默认的本地 Qdrant | 官方脚本连的是托管平台 `MemoryClient`，这里换成开源 `Memory`，对外接口相同。平台专有的 `custom_instructions` 在开源版里没有对应功能，因此不生效。embedding 默认用本地的 all-MiniLM-L6-v2；官方库默认是 OpenAI text-embedding-3-small，可以用 `METHOD_OPTS="embedder=openai:text-embedding-3-small"` 加 `OPENAI_API_KEY` 切换。两个 speaker 各用一个 Qdrant 目录 |
| A-Mem | `test_advanced.py::advancedMemAgent`（`add_memory` / `answer_question`）、`load_dataset.parse_conversation`，以及 `evaluate_dataset` 里建记忆的循环和缓存文件 | 用 `backend="openai"`（`OpenAIController`：json_schema、max_tokens 1000），只把客户端换掉以指向 vLLM。PerLTQA 的类别（≥11）按 category 4 传入，因为原版断言 category 只能是 1–5 |
| LightMem | `experiments/locomo/add_locomo.py::process_single_sample`（直接调用：LLMLingua-2 压缩 + LLMLingua-2 topic 切分 + 抽取 + offline update 0.9）；`search_locomo.py` 的 `QdrantEntryLoader` / `retrieve_combined` / `build_prompt_with_speaker_memories` | 按 README 中报告结果的设置：`qdrant_post_update`、combined top-60、all-MiniLM-L6-v2、flat 模式、不开 summary。脚本顶部要求用户自己填的变量（API、模型路径、输出目录）由 adapter 填好。同时最多 5 段对话并行（`add_locomo.py` 的 `MAX_WORKERS`） |
| SimpleMem | `main.SimpleMemSystem`、`test_locomo10.py::LoCoMoTester`（`convert_to_dialogues`、第 5 类专用的 `generate_category5_answer`）、`_process_single_question` 的检索/作答逻辑 | `config.py` 就是直接执行 `config.py.example`，只改了 endpoint 三行，另外把 `USE_STREAMING` 设为 False（输出文本相同，但非流式响应带 token 用量）。每段对话一个 LanceDB 目录（原版是每个 sample 前清空同一个库）。同时处理的对话共享同一个 Qwen3-Embedding 模型对象 |

所有官方代码里创建的 OpenAI 客户端，都会在构造之后被替换成 `common.TrackedOpenAI`。它只改传输层：
- 请求发到 vLLM；
- Qwen3 加上 `chat_template_kwargs.enable_thinking=False`；
- 如果一个请求只有 system 消息（mem0 和 LightMem 的作答步骤），改成 user 消息，因为 Gemma-3 的模板不支持单独的 system 轮；
- 去掉残留的 `<think>` 块；
- 按 build/answer 统计 token。

prompt、温度、max_tokens、response_format、重试和解析都保持官方原样。官方代码会打印每条 prompt，默认屏蔽这些输出，设置 `MEMEVAL_VERBOSE=1` 可以恢复。

category 5（adversarial）的处理：A-Mem 和 SimpleMem 使用各自官方的第 5 类流程；Mem0 和 LightMem 的官方脚本不评第 5 类，由 `run.py` 按 LoCoMo 原版的 `(a)/(b)` 选项改写问题，并对单字母回答做 `get_cat_5_answer` 映射。

模型相关的处理：
- Qwen3 通过 `chat_template_kwargs.enable_thinking=False` 关闭 thinking，输出中残留的 `<think>` 块会被去掉。
- mem0 和 LightMem 原版的回答步骤只发一条 system 消息，Gemma-3 的 chat template 不支持这种情况，这时会自动改为 user 消息（由 `TrackedOpenAI` 处理）。

超参全部来自官方代码本身，adapter 里不重复设置：mem0 每个 speaker top_k=30（`evaluation/Makefile`）；A-Mem k=10、evo_threshold=100；LightMem 压缩率 0.6、两个 buffer 各 512 token、更新阈值 0.9、检索 top-60；SimpleMem window 40/overlap 2、语义/关键词/结构化分别取 25/5/5、reflection 2 轮。
