import asyncio
from collections import defaultdict
import time
import httpx
import re
from transformers import AutoTokenizer
import jieba

import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
smooth = SmoothingFunction().method1


# Specify the URL or local path of the deployed reward model
RM_URL = "your_reward_model_url_or_path_here"

# Specify the tokenizer to use for the reward model
tokenizer = AutoTokenizer.from_pretrained("your_tokenizer_url_or_path_here")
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

async def get_scores_async(input_list: list[str], client: httpx.AsyncClient,) -> list[float]:
    data = {
        "model": "reward_model",
        "messages": input_list,
        "max_length": 8192
    }
    resp = await client.post(RM_URL, json=data, timeout=60.0)
    resp.raise_for_status()
    return resp.json()["scores"]


async def score_single_completion_async(
    solution_str: str,
    topic: str,
    extra_info: dict,
    client: httpx.AsyncClient,
    idx: int,
):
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

    one_input = tokenizer.apply_chat_template(
        one_input_list,
        tokenize=False,
        add_generation_prompt=False
    )

    rm_scores = await get_scores_async([one_input], client)

    return {
        "idx": idx,
        "quality_score": rm_scores[0],
        "topic": topic,
        "required_len": required_len,
        "original_output": solution_str,
        "cleaned_output": article,
    }




async def run_batch_async(solution_strs: list[str], topics: list[str], extra_infos: list[dict], start_idx: int):
    async with httpx.AsyncClient() as client:
        tasks = [
            score_single_completion_async(
                sol, topic, extra_info, client, start_idx + i
            )
            for i, (sol, topic, extra_info) in enumerate(
                zip(solution_strs, topics, extra_infos)
            )
        ]
        return await asyncio.gather(*tasks)



def compute_score(data_sources, solution_strs, ground_truths, extra_infos: list[dict], batch_size: int = 64, rollout: int = 8, ngram_n: int = 1, diversity_weight: float = 30.0):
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
                "score": quality + diversity_weight * div,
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
