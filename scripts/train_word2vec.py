"""Train Skip-gram and CBOW on COLD and collected slang comments."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import tempfile

from gensim.models import Word2Vec
from sklearn.decomposition import PCA

from check_slang import ROOT, TARGETS, make_tokenizer, read_comments


STOP_WORDS = frozenset("的 了 是 啊 呢 吧 吗 就 也 都 和 在 个 很".split())
CATEGORIES = {
    "slang_attack": (
        *TARGETS,
        *(
            "蠢货 菜鸡 大聪明 绷不住 傻逼 十八码 四八码 踏马 搬屎 魔怔 舔狗 塔码的 "
            "养蛊 难绷 依托答辩 神人 逆天 纯纯 鼠鼠 嘉豪 傻福 草泥马 滚粗 砖家 叫兽"
        ).split(),
    ),
    "negative_context": (
        "离谱 搞砸 下头 操作 失误 嘲讽 攻击 辱骂 恶心 无语 抱怨 不满 失望 气愤 "
        "欺负 反感 失败 嘲笑 出丑 恶意 窝囊 丢人现眼 扯淡 厌烦 麻烦 看不懂 无聊 拖延"
    ).split(),
    "positive": (
        "聪明 棒 优秀 厉害 满分 精彩 进步 喜欢 表扬 支持 感谢 认真 用心 赞同 满意 "
        "幸福 好看 善良 可爱 友好 团结 尊重 美好 成功 优点 公平 欣赏 佩服"
    ).split(),
    "neutral": (
        "烧烤 啤酒 考试 夜市 朋友 下班 游戏 比赛 电影 饮料 直播 学校 同学 老师 室友 "
        "工作 时间 手机 视频 电脑 家庭 生活 社区 文章 聊天 地方 新闻 语音"
    ).split(),
}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def read_cold(path, text_column):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = {name.strip().casefold(): name for name in reader.fieldnames or []}
        options = (text_column,) if text_column else ("text", "content", "comment", "sentence")
        field = next((columns[name.strip().casefold()] for name in options
                      if name.strip().casefold() in columns), None)
        if field is None:
            raise ValueError(f"COLD CSV 缺少文本列，可用 --text-column 指定。现有列：{reader.fieldnames}")
        comments = ((row.get(field) or "").strip() for row in reader)
        return list(dict.fromkeys(comment for comment in comments if comment))


def tokenize_rows(tokenizer, comments):
    sentences = []
    for comment in comments:
        tokens = [token.strip() for token in tokenizer.lcut(comment)]
        words = [
            word for word in tokens
            if word not in STOP_WORDS and not word.isnumeric()
            and any(character.isalnum() for character in word)
        ]
        if words:
            sentences.append(words)
    return sentences


def neighbors(model, word, count):
    if word not in model.wv:
        return []
    return [
        {"word": token, "sim": round(float(score), 6)}
        for token, score in model.wv.most_similar(word, topn=count)
    ]


def make_points(model):
    selected = [(word, category) for category, words in CATEGORIES.items()
                for word in words if word in model.wv]
    if len(selected) < 2:
        raise ValueError("可绘制的代表词不足两个，请补充语料。")
    pca = PCA(n_components=2)
    coordinates = pca.fit_transform([model.wv[word] for word, _ in selected])
    return [
        {"word": word, "category": category, "x": float(x), "y": float(y),
         "neighbors": neighbors(model, word, 5)}
        for (word, category), (x, y) in zip(selected, coordinates)
    ], [float(ratio) for ratio in pca.explained_variance_ratio_]


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as output:
        pending = Path(output.name)
        try:
            output.write(content)
        except OSError:
            output.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_experiment(path, payload):
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    write_text(path, content + "\n")
    if path.name == "word2vec_data.json":
        write_text(path.with_suffix(".js"), "window.word2vecData = " + content + ";\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--text-column")
    parser.add_argument("--slang", type=Path, default=ROOT / "data/slang_extra.txt")
    parser.add_argument("--dictionary", type=Path, default=ROOT / "data/user_dict.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "web/data/word2vec_data.json")
    parser.add_argument("--cold-sample", type=positive_int, default=2000)
    parser.add_argument("--oversample", type=positive_int, default=3)
    args = parser.parse_args()

    try:
        slang = read_comments(args.slang)
        if not slang:
            raise ValueError(f"黑话语料为空，请先填写 {args.slang}。")
        cold = read_cold(args.cold, args.text_column)
        slang_set = set(slang)
        cold = [comment for comment in cold if comment not in slang_set]
        if not cold:
            raise ValueError("COLD CSV 缺少可用评论，或评论与补充语料全部重复。")
        rng = random.Random(42)
        cold_sample = rng.sample(cold, min(args.cold_sample, len(cold)))
        tokenizer = make_tokenizer(args.dictionary)
        cold_tokens = tokenize_rows(tokenizer, cold_sample)
        slang_tokens = tokenize_rows(tokenizer, slang)
        unique_sentences = cold_tokens + slang_tokens
        token_counts = Counter(word for sentence in unique_sentences for word in sentence)
        document_counts = Counter(word for sentence in unique_sentences for word in set(sentence))
        sentences = cold_tokens + slang_tokens * args.oversample
        rng.shuffle(sentences)
        options = dict(
            vector_size=100, window=5, min_count=2, negative=10,
            epochs=30, seed=42, workers=1,
        )
        skipgram = Word2Vec(sentences, sg=1, **options)
        cbow = Word2Vec(sentences, sg=0, **options)
        points, variance = make_points(skipgram)
        comparison = {
            word: {
                "skipgram": neighbors(skipgram, word, 8),
                "cbow": neighbors(cbow, word, 8),
            }
            for word in (*TARGETS, "聪明", "棒")
        }
        focus = comparison["扎啤"]
        payload = {
            "sliding_window_demo": {
                "sentence": ["这人", "真是", "个", "伞兵", "操作", "太", "离谱"],
                "window_size": 2,
            },
            "words": points,
            "cbow_vs_skipgram_notes": {
                "target": "扎啤",
                "skipgram_top3": [item["word"] for item in focus["skipgram"][:3]],
                "cbow_top3": [item["word"] for item in focus["cbow"][:3]],
            },
            "neighbor_comparison": comparison,
            "training": {
                "cold_sampled": len(cold_sample),
                "slang_comments": len(slang),
                "cold_tokenized": len(cold_tokens),
                "slang_tokenized": len(slang_tokens),
                "slang_multiplier": args.oversample,
                "trained_sentences": len(sentences),
                "options": options,
                "pca_explained_variance_ratio": variance,
                "target_counts_before_oversampling": {
                    word: {"occurrences": token_counts[word], "comments": document_counts[word]}
                    for word in comparison
                },
            },
        }
        write_experiment(args.output, payload)
    except (OSError, UnicodeError, ValueError, RuntimeError) as error:
        parser.exit(2, f"训练失败：{error}\n")

    for word, counts in payload["training"]["target_counts_before_oversampling"].items():
        result = comparison[word]
        print(f"{word}：{counts['occurrences']} 次 / {counts['comments']} 条评论（过采样前）")
        for name, label in (("skipgram", "Skip-gram"), ("cbow", "CBOW")):
            top = ", ".join(f"{item['word']} {item['sim']:.3f}" for item in result[name])
            print(f"  {label}：{top or '未进入词表或没有可用近邻'}")
    print(f"输出 {len(points)} 个散点到 {args.output}")


if __name__ == "__main__":
    main()
