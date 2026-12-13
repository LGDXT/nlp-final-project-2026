"""Reproduce the current Word2Vec export and evaluate its frozen embeddings."""

import csv
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean
import unicodedata

from gensim.models import Word2Vec
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from check_slang import ROOT, make_tokenizer, read_comments
from train_word2vec import neighbors, read_cold, tokenize_rows


FOCUS_WORDS = ("扎啤", "老冯", "伞兵", "小丑")
MODES = {"skipgram": 1, "cbow": 0}
OTHER_SEEDS = (7, 11, 19, 23)
PROBE_SPLIT_SEED = 101
TEST_FRACTION = 0.2


def corpus_for_export(cold_path, tokenizer, training):
    supplemental = read_comments(ROOT / "data/slang_extra.txt")
    supplemental_set = set(supplemental)
    cold = [text for text in read_cold(cold_path, None) if text not in supplemental_set]
    rng = random.Random(42)
    cold_sample = rng.sample(cold, training["cold_sampled"])
    cold_tokens = tokenize_rows(tokenizer, cold_sample)
    slang_tokens = tokenize_rows(tokenizer, supplemental)
    tagged = [(tokens, False) for tokens in cold_tokens]
    tagged += [(tokens, True) for tokens in slang_tokens] * training["slang_multiplier"]
    rng.shuffle(tagged)
    mixed = [tokens for tokens, _ in tagged]
    only_cold = [tokens for tokens, is_slang in tagged if not is_slang]
    if len(mixed) != training["trained_sentences"] or len(supplemental) != training["slang_comments"]:
        raise ValueError("当前语料与网页训练结果的数量不一致，请先核对训练版本。")
    return mixed, only_cold, cold_sample + supplemental


def normalized_key(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in folded if character.isalnum())


def load_probe_rows(path, tokenizer, pretrained_texts, pretrained_tokens):
    seen_text = {normalized_key(text) for text in pretrained_texts}
    seen_tokens = {normalized_key("".join(tokens)) for tokens in pretrained_tokens}
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            text = row["TEXT"].strip()
            if row["label"] not in ("0", "1") or not text or normalized_key(text) in seen_text:
                continue
            sentences = tokenize_rows(tokenizer, [text])
            if not sentences:
                continue
            tokens = sentences[0]
            key = normalized_key("".join(tokens))
            if not key or key in seen_tokens:
                continue
            _, labels = groups.setdefault(key, (tokens, set()))
            labels.add(int(row["label"]))
    return [(tokens, next(iter(labels))) for tokens, labels in groups.values() if len(labels) == 1]


def embed_documents(model, documents):
    vectors = model.wv
    features = np.zeros((len(documents), vectors.vector_size), dtype=np.float32)
    covered = 0
    for index, tokens in enumerate(documents):
        known = [vectors.key_to_index[token] for token in tokens if token in vectors]
        if known:
            features[index] = vectors.vectors[known].mean(axis=0)
            covered += 1
    return normalize(features, copy=False), covered


def fit_probe(train_features, train_labels, test_features):
    classifier = LogisticRegression(solver="liblinear", max_iter=1000, random_state=42)
    return classifier.fit(train_features, train_labels).predict(test_features)


def classification_metrics(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "offensive_precision": precision_score(labels, predictions, zero_division=0),
        "offensive_recall": recall_score(labels, predictions, zero_division=0),
        "offensive_f1": f1_score(labels, predictions, zero_division=0),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def test_probes(cold_path, tokenizer, excluded_texts, mixed, models):
    rows = load_probe_rows(cold_path, tokenizer, excluded_texts, mixed)
    documents, labels = zip(*rows)
    train, test, y_train, y_test = train_test_split(
        documents, labels, stratify=labels, test_size=TEST_FRACTION, random_state=PROBE_SPLIT_SEED
    )
    majority = max((0, 1), key=y_train.count)
    results = {"majority": classification_metrics(y_test, [majority] * len(y_test))}
    tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, min_df=2, lowercase=False)
    tfidf_train = tfidf.fit_transform(" ".join(tokens) for tokens in train)
    tfidf_test = tfidf.transform(" ".join(tokens) for tokens in test)
    results["tfidf"] = classification_metrics(y_test, fit_probe(tfidf_train, y_train, tfidf_test))
    for name, model in models.items():
        vectors_train, _ = embed_documents(model, train)
        vectors_test, covered = embed_documents(model, test)
        prediction = fit_probe(vectors_train, y_train, vectors_test)
        results[name] = classification_metrics(y_test, prediction)
        results[name]["test_docs_with_known_words"] = covered
    return {
        "train_size": len(train),
        "test_size": len(test),
        "test_offensive": y_test.count(1),
        "test_focus_word_coverage": {word: sum(word in tokens for tokens in test) for word in FOCUS_WORDS},
        "models": results,
    }


def neighbor_stability(reference, sentences, options, architecture):
    per_word = {word: [neighbors(reference, word, 5)] for word in FOCUS_WORDS}
    for seed in OTHER_SEEDS:
        model = Word2Vec(sentences, sg=architecture, **{**options, "seed": seed})
        for word in FOCUS_WORDS:
            per_word[word].append(neighbors(model, word, 5))
    result = {}
    for word, rankings in per_word.items():
        sets = [{item["word"] for item in ranking} for ranking in rankings]
        shared = [len(left & right) for left, right in combinations(sets, 2)]
        result[word] = {
            "mean_shared_top_5": mean(shared),
            "min_shared_top_5": min(shared),
            "max_shared_top_5": max(shared),
            "all_seed_shared_neighbors": sorted(set.intersection(*sets)),
            "top_5_by_seed": {
                str(seed): ranking for seed, ranking in zip((options["seed"], *OTHER_SEEDS), rankings)
            },
        }
    return result


def main():
    cold_path = ROOT / "data/train.csv"
    export_path = ROOT / "web/data/word2vec_data.json"
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    training = exported["training"]
    options = training["options"]
    tokenizer = make_tokenizer(ROOT / "data/user_dict.txt")
    mixed, only_cold, excluded_texts = corpus_for_export(cold_path, tokenizer, training)
    models = {}
    for name, architecture in MODES.items():
        model = Word2Vec(mixed, sg=architecture, **options)
        for word, results in exported["neighbor_comparison"].items():
            actual = neighbors(model, word, 8)
            expected = results[name]
            if ([item["word"] for item in actual] != [item["word"] for item in expected]
                    or any(abs(a["sim"] - e["sim"]) > 0.00005 for a, e in zip(actual, expected))):
                raise ValueError(f"{name} 的 {word} 近邻无法复现网页结果，请核对语料和训练参数。")
        models[f"{name}_mixed"] = model
        models[f"{name}_cold"] = Word2Vec(only_cold, sg=architecture, **options)
    probes = test_probes(cold_path, tokenizer, excluded_texts, mixed, models)
    stability = {
        name: neighbor_stability(models[f"{name}_mixed"], mixed, options, architecture)
        for name, architecture in MODES.items()
    }
    result = {
        "export_reproduced": True,
        "training": training,
        "cold_only_focus_words_in_vocab": {
            word: word in models["skipgram_cold"].wv for word in FOCUS_WORDS
        },
        "seeds": [options["seed"], *OTHER_SEEDS],
        "neighbor_stability": stability,
        "classification_probe": probes,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
