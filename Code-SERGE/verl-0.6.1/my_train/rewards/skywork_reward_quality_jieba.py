import asyncio
from collections import defaultdict
import time
import httpx
import re
from transformers import AutoTokenizer
import jieba
import requests
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
smooth = SmoothingFunction().method1


# Base URL of the deployed reward model service
BASE_URL = "your_reward_model_server_url_here"

# Local path or HuggingFace hub ID of the tokenizer
tokenizer = AutoTokenizer.from_pretrained("your_tokenizer_path_or_hub_id_here")

# Local path or HuggingFace hub ID of the reward model
MODEL_NAME = "your_reward_model_path_or_hub_id_here"


def clean_text(text):
    cleaned = re.sub(r'[\(（\[【][^\)）\]】]+[\)）\]】]', '', str(text))
    return cleaned.strip()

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


def compute_ngrams(tokens, n):
    return set(
        tuple(tokens[i:i+n])
        for i in range(len(tokens) - n + 1)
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
        scores_i.append(1-np.mean(scores))
    
    diversity_score = scores_i

    return diversity_score


def compute_group_diversity(texts: list[str], n: int = 4):
    all_ngrams = []
    for text in texts:
        tokens = tokenize(text)  
        ngrams = compute_ngrams(tokens, n)
        all_ngrams.append(ngrams)

    diversity_scores = []
    for i, ngrams_i in enumerate(all_ngrams):
        other_ngrams = set()
        for j, ngrams_j in enumerate(all_ngrams):
            if j != i:
                other_ngrams.update(ngrams_j)
        unique_ngrams = ngrams_i - other_ngrams

        score = len(unique_ngrams) / len(ngrams_i) if ngrams_i else 0.0
        diversity_scores.append(round(score, 4))
    return diversity_scores




async def score_single_completion_async(solution_str: str, topic: str, extra_info: dict, idx: int,):
    article = clean_text(solution_str)
    required_len = extra_info.get("required_len")

    one_input_list = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": (
                "请你作为一名自媒体创作者，根据一个选题撰写一篇短视频口播文案，"
                f"文案长度大约 {required_len} 字左右。\n\n"
                f"# 选题\n{topic}\n\n"
                "## 输出\n"
                "直接输出一篇满足要求的文案，输出文案本身，不需要标题，不要输出文案之外的任何其它内容。"
            )
        },
        {"role": "assistant", "content": article}
    ]

    formatted_text = tokenizer.apply_chat_template(
        one_input_list,
        tokenize=False
    )

    if tokenizer.bos_token is not None and formatted_text.startswith(tokenizer.bos_token):
        formatted_text = formatted_text[len(tokenizer.bos_token):]

    payload = {
        "model": MODEL_NAME,
        "text": [formatted_text]
    }

    def _call_sglang():
        response = requests.post(BASE_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result[0]["embedding"][0]

    try:
        quality_score = await asyncio.to_thread(_call_sglang)
    except Exception as e:
        print(f"[SGLANG RM ERROR] idx={idx}, topic={topic}, err={e}")
        quality_score = 0.0  


    return {
        "idx": idx,
        "quality_score": quality_score,
        "topic": topic,
        "required_len": required_len,
        "original_output": solution_str,
        "cleaned_output": article,
    }




async def run_batch_async(solution_strs: list[str], topics: list[str], extra_infos: list[dict], start_idx: int,):
    tasks = [
        score_single_completion_async(sol, topic, extra_info, start_idx + i,)
        for i, (sol, topic, extra_info) in enumerate(
            zip(solution_strs, topics, extra_infos)
        )
    ]
    return await asyncio.gather(*tasks)




def compute_score(data_sources, solution_strs, ground_truths, extra_infos: list[dict], batch_size: int = 64, rollout: int = 8, ngram_n: int = 1, diversity_weight: float = 50.0):
    # breakpoint()
    N = len(solution_strs)
    results = [None] * N
    all_outputs = []
    for start in range(0, N, batch_size):
        batch_outputs = asyncio.run(
            run_batch_async(
                solution_strs[start:start + batch_size],
                ground_truths[start:start + batch_size],
                extra_infos[start:start + batch_size],
                start_idx=start,
            )
        )
        all_outputs.extend(batch_outputs)
    # breakpoint()
    topic2group = defaultdict(list)
    for g in all_outputs:
        topic2group[g["topic"]].append(g)

    # breakpoint()

    for topic, group in topic2group.items():
        texts = [g["cleaned_output"] for g in group]
        diversity_scores = compute_group_diversity(texts, n=ngram_n)    
        # diversity_scores = pairwise_bleu_n(texts, n=ngram_n)

        for g, div in zip(group, diversity_scores):
            idx = g["idx"]
            quality = g["quality_score"]

            results[idx] = {
                "score": quality,   
                "topic": g["topic"],
                "required_len": g["required_len"],
                "original_output": g["original_output"],
                "cleaned_output": g["cleaned_output"],
                "quality_score": quality,
                "diversity_score": div,
            }
    # breakpoint()

    assert all(r is not None for r in results)

    return results

