"""Compare default and custom segmentation on the collected comments."""

import argparse
from collections import Counter
from pathlib import Path

import jieba


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("扎啤", "老冯", "伞兵", "小丑", "乐子", "急了")


def read_comments(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return list(dict.fromkeys(line.strip() for line in lines if line.strip()))


def make_tokenizer(dictionary):
    tokenizer = jieba.Tokenizer()
    tokenizer.load_userdict(str(dictionary))
    return tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slang", type=Path, default=ROOT / "data/slang_extra.txt")
    parser.add_argument("--dictionary", type=Path, default=ROOT / "data/user_dict.txt")
    args = parser.parse_args()

    try:
        comments = read_comments(args.slang)
        if not comments:
            parser.exit(2, f"语料为空，请在 {args.slang} 中每行填写一条评论。\n")
        custom_tokenizer = make_tokenizer(args.dictionary)
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(2, f"无法读取语料或词典：{error}\n")

    default_tokenizer = jieba.Tokenizer()
    default_counts = Counter()
    custom_counts = Counter()
    comment_counts = Counter()
    missed_examples = {word: [] for word in TARGETS}

    for comment in comments:
        default_tokens = Counter(default_tokenizer.lcut(comment))
        tokens = custom_tokenizer.lcut(comment)
        custom_tokens = Counter(tokens)
        for word in TARGETS:
            default_counts[word] += default_tokens[word]
            custom_counts[word] += custom_tokens[word]
            comment_counts[word] += int(custom_tokens[word] > 0)
            if comment.count(word) > custom_tokens[word]:
                missed_examples[word].append((comment, tokens))

    print(f"去重后共 {len(comments)} 条评论")
    for word in TARGETS:
        print(
            f"{word} | 默认分词 {default_counts[word]} 次"
            f" | 加词典后 {custom_counts[word]} 次"
            f" | 分布在 {comment_counts[word]} 条评论"
            f" | 待检查 {len(missed_examples[word])} 条"
        )
        for comment, tokens in missed_examples[word][:3]:
            print(f"  {comment}")
            print("  分词结果 " + " / ".join(tokens))


if __name__ == "__main__":
    main()
