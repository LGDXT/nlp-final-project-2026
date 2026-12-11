# 自然语言处理期末大作业（2026）

围绕课程知识点 **「文本表示（Word2Vec 核心原理可视化与 BERT 动态对比）」**，以 **“网络黑话（谐音/语义漂移）→ 阴阳怪气（反讽）”** 为贯穿案例主线，面向零基础读者把算法原理、局限与演进讲透、展示透、可视化透。

## 文档导航

- [成员 A 工作交接](./docs/member_a_handoff.md)记录当前成果、文件用途、复现方法和 BERT 接入位置。
- [文本表示零基础到进阶教学文档.md](./文本表示零基础到进阶教学文档.md)：从 One-Hot / LSA 到 Word2Vec（CBOW、Skip-gram、负采样）与 BERT（Self-Attention、MLM）的完整渐进式教程，含统一贯穿例句、公式推导、误区纠偏与 10 道双人自测题。
- [项目全程手操手册.md](./项目全程手操手册.md)：双人 50% / 50% 纵向双核分工方案，以及从环境搭建、语料准备、Python 实验、ECharts 交互可视化网页、AI 伴学记录、模板文档到 3–5 分钟视频打包的 7 天全程手操指南。

## 成员 A 本地运行

在项目根目录打开 PowerShell。环境建好后，可以直接调用它的 Python。

1. 在 `data/slang_extra.txt` 中用 UTF-8 保存去敏后的社区评论，每行一条。自定义词典在 `data/user_dict.txt`。
2. 运行分词检查。输出包括目标词未经和经过自定义词典时的词频、覆盖评论数，以及需要检查的切词。
3. 将 COLD 的训练 CSV 放到 `data/train.csv`，再运行训练。其他文件名可用 `--cold 路径` 指定，非标准文本列可用 `--text-column 列名` 指定。

```powershell
.\.venv\Scripts\python.exe .\scripts\check_slang.py
.\.venv\Scripts\python.exe .\scripts\train_word2vec.py
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1 --directory web
```

训练默认最多抽取 2,000 条 COLD 评论，将补充语料按 3 倍合入，并输出过采样前的词频与覆盖评论数。两种模型的近邻，以及用于网页的 PCA 坐标，都存入 `web/data/word2vec_data.json`。

启动服务器后打开 [本地可视化网页](http://127.0.0.1:8000)。也可以直接双击 `web/index.html`，此时页面会读取训练同时生成的 `web/data/word2vec_data.js`。词向量散点图需要先完成训练，并可访问 ECharts CDN。

滑动窗口的「换一句」可随机切换教学例句。散点图的「换一组词」会在当前训练词表的候选中重抽，保留已入词表的「扎啤」「老冯」「伞兵」「小丑」，并沿用候选词共同的 PCA 坐标和坐标轴。

在其他电脑上使用 Python 3.11 及 uv 重建环境：

```powershell
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -r .\requirements-a.txt
```
