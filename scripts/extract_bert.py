import json
import os

# 必须在导入 transformers 之前设置国内镜像，防止下载模型超时
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer

# ==================== 1. 路径与模型配置 ====================
TEST_CSV_PATH = "data/bert_test_pairs.csv"
OUTPUT_JSON_PATH = "web/data/bert_data.json"
MODEL_NAME = "bert-base-chinese"


def cosine_sim(v1, v2):
    """计算两个一维向量之间的余弦相似度"""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom > 0 else 0.0


def find_sublist_indices(tokens, sub_tokens):
    """在 BERT 字粒度切分结果中，找到目标词对应的连续索引位置"""
    n, m = len(tokens), len(sub_tokens)
    for i in range(n - m + 1):
        if tokens[i : i + m] == sub_tokens:
            return list(range(i, i + m))
    return []


def main():
    if not os.path.exists(TEST_CSV_PATH):
        raise FileNotFoundError(f"找不到 {TEST_CSV_PATH}，请先按阶段一 1.3 节创建该 CSV 文件！")

    df = pd.read_csv(TEST_CSV_PATH, encoding="utf-8")
    print(f"[信息] 已读取 {len(df)} 条配对测试句，包含目标词：{df['target_word'].unique().tolist()}")

    # ==================== 2. 加载中文 BERT（首次运行会自动下载约 400MB） ====================
    print(f"[信息] 正在加载模型 {MODEL_NAME}（首次运行需下载约 400MB，请耐心等待）...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    try:
        # 新版 transformers 需显式指定 eager 才能稳定返回 attentions 矩阵
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            output_hidden_states=True,
            output_attentions=True,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            output_hidden_states=True,
            output_attentions=True,
        )
    model.eval()  # 切换到推理模式（不训练、不更新参数）

    # ==================== 3. 对每条句子做前向推理，缓存所有层隐向量与注意力 ====================
    records = []
    with torch.no_grad():
        for _, row in df.iterrows():
            sent_id = str(row["id"])
            target_word = str(row["target_word"]).strip()
            label = str(row["label"]).strip()
            sentence = str(row["sentence"]).strip()

            inputs = tokenizer(sentence, return_tensors="pt")
            tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
            sub_tokens = tokenizer.tokenize(target_word)
            target_indices = find_sublist_indices(tokens, sub_tokens)

            if not target_indices:
                print(f"[警告] 句子 {sent_id} 中未匹配到目标词 '{target_word}'，已跳过：{sentence}")
                continue

            outputs = model(**inputs)
            # hidden_states 共 13 层（0=静态输入层，1~12=第 1~12 层 Transformer 输出）
            layer_vecs = {}
            for layer_idx in range(8, 13):
                hidden = outputs.hidden_states[layer_idx][0].numpy()  # 形状: [seq_len, 768]
                # 目标词可能由多个汉字组成（如“聪”“明”），对对应位置取平均得到词向量
                layer_vecs[layer_idx] = hidden[target_indices].mean(axis=0)

            # 提取各层 Attention（形状: [12_heads, seq_len, seq_len]）
            layer_attns = {
                layer_idx: outputs.attentions[layer_idx - 1][0].numpy()
                for layer_idx in range(8, 13)
            }

            records.append({
                "id": sent_id,
                "target_word": target_word,
                "label": label,
                "sentence": sentence,
                "tokens": tokens,
                "target_indices": target_indices,
                "layer_vecs": layer_vecs,
                "layer_attns": layer_attns,
            })

    # ==================== 4. 自动实测第 8~12 层，挑选“正常 vs 反讽”分离最清晰的一层 ====================
    print("\n===== 自动测试 BERT 第 8~12 层语义分离度（以 '聪明' 为基准） =====")
    best_layer = 10
    best_gap = -999.0

    probe_records = [r for r in records if r["target_word"] == "聪明"]
    if not probe_records:
        probe_records = records

    for layer_idx in range(8, 13):
        normal_vecs = [r["layer_vecs"][layer_idx] for r in probe_records if r["label"] == "normal"]
        other_vecs = [r["layer_vecs"][layer_idx] for r in probe_records if r["label"] != "normal"]

        # 计算类内平均相似度（正常-正常、阴阳-阴阳）与跨类平均相似度（正常-阴阳）
        intra_sims = []
        for group in (normal_vecs, other_vecs):
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    intra_sims.append(cosine_sim(group[i], group[j]))
        inter_sims = [cosine_sim(a, b) for a in normal_vecs for b in other_vecs]

        mean_intra = float(np.mean(intra_sims)) if intra_sims else 0.0
        mean_inter = float(np.mean(inter_sims)) if inter_sims else 0.0
        gap = mean_intra - mean_inter
        print(f"  第 {layer_idx:2d} 层 | 同类平均相似度: {mean_intra:.4f} | 跨类平均相似度: {mean_inter:.4f} | 分离度差值: {gap:+.4f}")

        if gap > best_gap:
            best_gap = gap
            best_layer = layer_idx

    print(f"[选定] 自动选定分离效果最清晰的第 {best_layer} 层用于可视化与对比！")

    # ==================== 5. 按目标词分别做 2D PCA 降维 + 计算代表性句对相似度 ====================
    contextual_points = []
    pair_similarities = []

    for tw in df["target_word"].unique():
        tw_records = [r for r in records if r["target_word"] == tw]
        if len(tw_records) < 2:
            continue

        vecs = np.array([r["layer_vecs"][best_layer] for r in tw_records])
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(vecs)

        for idx, r in enumerate(tw_records):
            contextual_points.append({
                "target_word": tw,
                "id": r["id"],
                "label": r["label"],
                "sentence": r["sentence"],
                "x": round(float(coords[idx, 0]), 4),
                "y": round(float(coords[idx, 1]), 4),
            })

        # 取第 1 条正常句 vs 第 1 条阴阳/黑话句，展示 Word2Vec(恒为1.0) vs BERT 真实相似度
        normals = [r for r in tw_records if r["label"] == "normal"]
        others = [r for r in tw_records if r["label"] != "normal"]
        if normals and others:
            ra, rb = normals[0], others[0]
            sim_ab = cosine_sim(ra["layer_vecs"][best_layer], rb["layer_vecs"][best_layer])
            pair_similarities.append({
                "target_word": tw,
                "sent_a": ra["sentence"],
                "sent_b": rb["sentence"],
                "word2vec_sim": 1.0,
                "bert_sim": round(sim_ab, 4),
            })
            print(f"\n[对比] 目标词「{tw}」：Word2Vec 相似度 = 1.0000 | BERT(第{best_layer}层) 相似度 = {sim_ab:.4f}")
            print(f"       正常句: {ra['sentence']}")
            print(f"       反讽/黑话句: {rb['sentence']}")

    # ==================== 6. 提取代表句的 Self-Attention 热力图矩阵 ====================
    # 为每个目标词各挑 1 条正常句 + 1 条阴阳/黑话句，对 12 个注意力头取平均，并去掉首尾 [CLS]/[SEP]
    attention_examples = []
    for tw in df["target_word"].unique():
        tw_records = [r for r in records if r["target_word"] == tw]
        picks = []
        normals = [r for r in tw_records if r["label"] == "normal"]
        others = [r for r in tw_records if r["label"] != "normal"]
        if normals:
            picks.append(normals[0])
        if others:
            picks.append(others[0])

        for r in picks:
            attn_all_heads = r["layer_attns"][best_layer]  # [12, seq_len, seq_len]
            attn_mean = attn_all_heads.mean(axis=0)        # 对 12 个头求平均: [seq_len, seq_len]
            # 去掉索引 0 ([CLS]) 和最后一个索引 ([SEP])，让热力图更干净
            clean_tokens = r["tokens"][1:-1]
            clean_matrix = attn_mean[1:-1, 1:-1]
            # 重新按行归一化，使每行注意力权重之和为 1，热力图对比更直观
            row_sums = clean_matrix.sum(axis=1, keepdims=True)
            clean_matrix = np.divide(
                clean_matrix,
                row_sums,
                out=np.zeros_like(clean_matrix),
                where=row_sums > 0,
            )

            attention_examples.append({
                "id": r["id"],
                "target_word": tw,
                "label": r["label"],
                "sentence": r["sentence"],
                "layer": best_layer,
                "head": "avg_12_heads",
                "tokens": clean_tokens,
                "matrix": [[round(float(val), 4) for val in row] for row in clean_matrix],
            })

    # ==================== 7. 导出 JSON ====================
    export_data = {
        "selected_layer": best_layer,
        "contextual_points": contextual_points,
        "pair_similarities": pair_similarities,
        "attention_examples": attention_examples,
    }

    os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)
    output_js_path = os.path.splitext(OUTPUT_JSON_PATH)[0] + ".js"
    with open(output_js_path, "w", encoding="utf-8") as f:
        f.write("window.bertData = ")
        json.dump(export_data, f, ensure_ascii=False)
        f.write(";\n")
    print(f"\n[成功] 已导出 BERT 可视化数据到：{OUTPUT_JSON_PATH} 与 {output_js_path}")


if __name__ == "__main__":
    main()
