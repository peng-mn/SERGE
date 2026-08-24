import pandas as pd
import numpy as np
from collections import Counter
from tqdm import tqdm
import re
import jieba

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

# ============ 配置区域 =================
EXCEL_PATH = "generate_results.xlsx"
MAX_ROWS = 100

SBERT_PATH = "/home/pretrained_models/sbert-base-chinese-nli"
smooth = SmoothingFunction().method1

sbert = SentenceTransformer(SBERT_PATH)

# ============ jieba =================
def jieba_tokenize(text: str):
    return list(jieba.cut(text, cut_all=False))

STRUCTURAL_PUNCT = re.compile(r'[“”‘’"《》（）【】〈〉\[\]\(\)]')

def clean_tokens(tokens):
    cleaned = []
    for t in tokens:
        t = STRUCTURAL_PUNCT.sub("", t)
        if t.strip():
            cleaned.append(t)
    return cleaned

def tokenize(text: str):
    tokens = jieba_tokenize(text)
    tokens = clean_tokens(tokens)
    return tokens

# ============ n-gram =================
def compute_ngrams(tokens, n):
    return set(
        tuple(tokens[i:i+n])
        for i in range(len(tokens) - n + 1)
    )

# ============ BLEU =================
def bleu_n_multi(candidate, references_list, n):
    cand = tokenize(candidate)
    refs = [tokenize(r) for r in references_list if isinstance(r, str)]

    if not cand or not refs:
        return 0.0

    weights = tuple([1.0 / n] * n)

    return sentence_bleu(
        refs,
        cand,
        weights=weights,
        smoothing_function=smooth
    )


def bleu_n_single(candidate, reference, n):
    cand = tokenize(candidate)
    ref = tokenize(reference) if isinstance(reference, str) else []

    if not cand or not ref:
        return 0.0

    weights = tuple([1.0 / n] * n)

    return sentence_bleu(
        [ref],
        cand,
        weights=weights,
        smoothing_function=smooth
    )


def pairwise_bleu_n(corpus, n):
    scores_i = []

    for i in range(len(corpus)):
        scores = [
            bleu_n_single(corpus[i], corpus[j], n)
            for j in range(len(corpus)) if i != j
        ]
        scores_i.append(np.mean(scores))

    return np.mean(scores_i)


def self_bleu_n(corpus, n):
    scores = []

    for i in range(len(corpus)):
        refs = corpus[:i] + corpus[i + 1:]
        scores.append(bleu_n_multi(corpus[i], refs, n))

    return np.mean(scores)


# ============ Distinct-n =================
def compute_group_diversity(texts, n=4):
    all_ngrams = []
    for text in texts:
        tokens = tokenize(text)
        ngrams = compute_ngrams(tokens, n)
        all_ngrams.append(ngrams)

    scores = []
    for i, ng_i in enumerate(all_ngrams):
        others = set().union(*(ng for j, ng in enumerate(all_ngrams) if j != i))
        score = len(ng_i - others) / len(ng_i) if ng_i else 0.0
        scores.append(score)

    return np.mean(scores)

# ============ Cosine =================
def cosine_similarity_score(corpus):
    emb = sbert.encode(corpus, batch_size=8, show_progress_bar=False)
    emb = normalize(emb)
    sim = cosine_similarity(emb)

    scores = []
    for i in range(len(corpus)):
        scores.append(np.mean(np.delete(sim[i], i)))
    return np.mean(scores)

# ============ each topic =================
def eval_one_topic(texts):
    texts = [str(x) for x in texts if isinstance(x, str) and x.strip()]
    if len(texts) < 2:
        return None

    res = {}

    for n in [1, 2, 3, 4]:
        res[f"Pairwise-BLEU-{n}"] = pairwise_bleu_n(texts, n)
    for n in [1, 2, 3, 4]:
        res[f"Self-BLEU-{n}"] = self_bleu_n(texts, n)

    res.update({
        "Distinct-1": compute_group_diversity(texts, 1),
        "Distinct-2": compute_group_diversity(texts, 2),
        "Distinct-3": compute_group_diversity(texts, 3),
        "Distinct-4": compute_group_diversity(texts, 4),
        "Cosine": cosine_similarity_score(texts),
    })

    return res


# ============ all topics =================
def eval_all_topics(df):
    metric_sum = Counter()
    valid_cnt = 0

    for _, row in tqdm(df.iterrows(), total=len(df)):
        texts = [row[f"文案{i}"] for i in range(1, 9)]
        res = eval_one_topic(texts)
        if res is None:
            continue
        for k, v in res.items():
            metric_sum[k] += v
        valid_cnt += 1

    return {k: round(v / valid_cnt, 4) for k, v in metric_sum.items()}

# ============ main =================
def main():
    df = pd.read_excel(EXCEL_PATH).head(MAX_ROWS)
    res = eval_all_topics(df)

    for k, v in res.items():
        print(f"{k:<20}: {v:.4f}")

if __name__ == "__main__":
    main()
