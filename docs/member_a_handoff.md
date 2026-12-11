# 成员 A 工作交接

项目主题为「从网络黑话到反讽的文本表示」。成员 A 负责 Word2Vec 训练、近邻分析和网页的前两幕。成员 B 的 BERT 部分可接在同一页面后半段。

## 已完成的工作

| 模块 | 当前成果 |
|---|---|
| 环境和分词 | Python 3.11 环境已跑通。jieba 加载自定义词典后，可检查「扎啤」「老冯」「伞兵」「小丑」等是否切成完整词，并统计词频和覆盖评论数。 |
| 语料准备 | 补充语料共 65 条，包括 40 条有网址的网络片段、10 条人工构造句和 15 条原有用户补充句。来源表记录其中 50 条的来源及用法。候选表另存 50 条网络片段。 |
| Word2Vec 实验 | 从 COLD 抽取 2,000 条评论，补充语料每条计入 3 次，共 2,195 条训练样本。在同一语料上训练 Skip-gram 和 CBOW，并计算两种模型的 Top-K 余弦近邻。 |
| 可视化 | 已有 One-Hot、LSA、可换句的滑动窗口和可换词的散点图。滑动窗口支持 CBOW 与 Skip-gram，有 6 条教学例句。散点图从 84 个候选中展示 30 个，保留「扎啤」「老冯」「伞兵」「小丑」，换组时沿用同一 PCA 投影和坐标轴。 |
| 评测 | 已复现网页导出的近邻，完成仅用 COLD 的对照训练、5 个随机种子的近邻稳定性检查，以及 4,722 条留出评论上的冒犯分类对照。 |

## 文件索引

路径以项目根目录为起点。GitHub 同步时保留原目录结构。

| 文件 | 作用 |
|---|---|
| [`README.md`](../README.md) | 项目入口和成员 A 的运行说明。 |
| [`.gitignore`](../.gitignore) | 仓库使用的忽略规则，覆盖虚拟环境、缓存和本地 COLD 原始 CSV。 |
| [`requirements-a.txt`](../requirements-a.txt) | 成员 A 的 Python 依赖清单，包括 jieba、gensim 和 scikit-learn。 |
| [`项目全程手操手册.md`](../项目全程手操手册.md) | 团队分工、实验计划、BERT 接入约定与最终提交要求。 |
| [`文本表示零基础到进阶教学文档.md`](../文本表示零基础到进阶教学文档.md) | 文本表示原理、教学例句和自测，供准备讲解时参考。 |
| [`data/slang_extra.txt`](../data/slang_extra.txt) | 实际进入 Word2Vec 的补充语料。UTF-8，每行一句。 |
| [`data/user_dict.txt`](../data/user_dict.txt) | jieba 自定义词典，例如保留「十八码」「四八码」「依托答辩」为词元。 |
| [`data/slang_extra_sources.csv`](../data/slang_extra_sources.csv) | 已采用语料的来源记录。包含正文、来源、目标词、用法、链接和语境说明。 |
| [`data/slang_web_candidates.csv`](../data/slang_web_candidates.csv) | 网络候选语料与出处，供后续筛选和追溯。 |
| `data/train.csv` | 本地 COLD 训练集。Word2Vec 读取 `TEXT`，评测脚本另外使用 `label`。需要复现训练或评测时下载到这个路径。 |
| [`scripts/check_slang.py`](../scripts/check_slang.py) | 比较默认分词和自定义词典分词，输出目标词词频、覆盖评论数及待检查的例句。也提供其他脚本复用的读取和分词函数。 |
| [`scripts/train_word2vec.py`](../scripts/train_word2vec.py) | 抽样、清洗、混合语料、训练两种 Word2Vec、计算近邻、做 PCA 并导出两份网页数据。 |
| [`scripts/evaluate_word2vec.py`](../scripts/evaluate_word2vec.py) | 复现当前网页近邻，运行 COLD 对照、分类评测与多种子稳定性检查。结果以 JSON 输出到终端。 |
| [`web/index.html`](../web/index.html) | 网页入口。目前包含成员 A 的背景说明、滑动窗口和散点图。 |
| [`web/style.css`](../web/style.css) | 网页布局、按钮、词块和图表样式，由两人共同合并。 |
| [`web/module_a.js`](../web/module_a.js) | 控制滑动窗口、随机换句、散点图换组和近邻提示。 |
| [`web/data/word2vec_data.json`](../web/data/word2vec_data.json) | HTTP 模式下的网页数据。有代表词坐标、近邻、模型比较和训练统计。 |
| [`web/data/word2vec_data.js`](../web/data/word2vec_data.js) | 同一批训练结果的 JavaScript 副本，供直接双击 `web/index.html` 时加载。 |
| [`docs/word2vec_evaluation.json`](word2vec_evaluation.json) | 本次评测的完整记录，包括分类分数、混淆矩阵和各随机种子的近邻。 |

`.venv/`、`.uv-python/`、`.uv-cache/` 和 `__pycache__/` 属于本地环境，队友在自己的电脑上生成即可。

## 如何运行

只看网页时，在项目根目录用已有的 Python 3 启动静态服务。散点图会加载已导出的数据，ECharts 从 CDN 加载。

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

启动后打开 [本地演示网页](http://127.0.0.1:8000/)。使用项目虚拟环境时，可把命令里的 `python` 换成 `.\.venv\Scripts\python.exe`。

复现训练和评测时，在项目根目录的 PowerShell 执行以下命令。已验证的版本为 Python 3.11.16、jieba 0.42.1、gensim 4.4.0、scikit-learn 1.9.1 和 NumPy 2.4.6。

```powershell
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -r .\requirements-a.txt
.\.venv\Scripts\python.exe .\scripts\check_slang.py
.\.venv\Scripts\python.exe .\scripts\train_word2vec.py
.\.venv\Scripts\python.exe .\scripts\evaluate_word2vec.py
```

运行脚本前将 COLD 训练集放到 `data/train.csv`。当前副本的 SHA-256 为 `16ca7955bdcaf90f5d8ac39e51eb3eda15320caa1e730ed45cb5e8ca8cd0d5e8`。修改语料或词典后，先重训以同步两个网页数据文件，再重新评测。 [COLD 训练集下载](https://huggingface.co/datasets/thu-coai/cold/resolve/main/train.csv)

## 网页数据与 BERT 合并

| Word2Vec JSON 字段 | 工具或网页如何使用 |
|---|---|
| `sliding_window_demo` | 页面打开时的初始例句，含 `sentence` 词元列表和 `window_size`。其他五句教学例句定义在 `web/module_a.js` 中。 |
| `words` | 散点候选。每项含 `word`、`category`、二维 `x` 与 `y`，以及 `neighbors`。近邻项含 `word` 和 `sim`。坐标来自 Skip-gram 的 PCA，`sim` 来自原始 100 维词向量。 |
| `neighbor_comparison` | 按目标词索引，`skipgram` 和 `cbow` 分别给出两种模型的原始空间近邻。 |
| `cbow_vs_skipgram_notes` | 两种模型对「扎啤」的前三个近邻。 |
| `training` | 抽样数、过采样倍率、训练参数、PCA 解释方差比例以及过采样前的目标词频。 |

合并时，在 `web/index.html` 中「黑话词向量散点图」之后加入 BERT 模块。手册约定的 BERT 接入路径是 `web/module_b.js` 和 `web/data/bert_data.json`。BERT 的脚本可用模块或独立作用域，DOM ID 使用独立名称，避免与成员 A 已有的 `#mode`、`#tokens`、`#pairs` 和 `#chart` 冲突。两人一起核对入口页和样式。

演示衔接可用「喝扎啤」和用「扎啤」称呼他人的句子。两句话里如果切出同一个 `扎啤` 词元，Word2Vec 会查到同一个静态向量。BERT 部分可以继续展示同一字词在不同句子里的表示。

## 评测结果与待交付内容

用冻结的词向量生成评论特征，再训练逻辑回归分类器。测试集包含 4,722 条未参与词向量训练的 COLD 评论。

| 分类特征 | 准确率 | 冒犯类 F1 |
|---|---:|---:|
| TF-IDF | 89.01% | 88.68% |
| Skip-gram，COLD 加补充语料 | 81.55% | 81.46% |
| CBOW，COLD 加补充语料 | 75.48% | 75.10% |

测试集分词后没有出现「扎啤」「老冯」「伞兵」「小丑」。这些分数衡量评论级分类表现，四个目标词的黑话义仍需单独的标注测试集。汇报可以用实际近邻说明语料的影响。例如，「扎啤」多次训练都靠近「一瓶」「喝」，「伞兵」多次靠近跳伞梗语境里的词。

当前目录已具备成员 A 的实验与演示文件。正式课程报告、PPT 第 2–6 页、成员 A 录屏讲解、AI 伴学记录和两人共同打包是手册中的剩余交付。
