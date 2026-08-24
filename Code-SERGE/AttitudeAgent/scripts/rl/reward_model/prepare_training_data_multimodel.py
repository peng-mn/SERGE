# -*- coding:utf-8 -*-
import os
import sys
script_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(script_dir)

from utils.read_mysql import get_database_connection, read_data
import json
import re
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import logging
import time
from typing import List, Dict, Tuple
from call_llm import get_llm_wrapper
import jsonlines
import traceback
import requests
import asyncio
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib
from common import call_ali_model, req_qwen3, request_web_search
from gpt5 import call_openai_model_async,call_deepseek_doubao_async
import random
import pandas as pd
from multi_prompts import generate_topic_prompt, simple_generate_topic_prompt, simple_prompt, complex_prompt, complex_prompt_article,distill_article_prompt_article,eval_prompt
import asyncio
import os
import json
import random
import time
import jsonlines
import pandas as pd
from tqdm import tqdm
import json
import pandas as pd
import math
from collections import Counter

log_file = os.path.join(script_dir, f"../logs/reward_model/eval_test_20251203.log")
my_format = '%(asctime)s : %(filename)s : %(funcName)s : %(lineno)s : %(levelname)s - %(message)s'
my_datefmt = '%Y-%m-%d %H:%M:%S'
logging.basicConfig(level=logging.INFO, format=my_format, datefmt=my_datefmt, filename=log_file, filemode="a")
logger = logging.getLogger('__file__')
console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter(my_format, my_datefmt)
console.setFormatter(formatter)
logger.addHandler(console)

# Number of topics analysed per video
def analyze_single_video_topics(json_path: str,
                                excel_path: str = "topic_video_wordcount.xlsx",
                                interval_path: str = "wordcount_intervals.xlsx"):
    import json, pandas as pd, math, re

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records, word_counts = [], []

    for item in data:
        videos = item.get("videos", [])
        if len(videos) == 1:
            text = videos[0].get("audio_asr_content", "")
            text_clean = re.sub(r"\s+", "", text) 
            count = len(text_clean)
            records.append([item.get("showed_title", ""), count, text])
            word_counts.append(count)

    pd.DataFrame(records, columns=["选题名称", "字数", "文案内容"]).to_excel(excel_path, index=False)

    if word_counts:
        max_bin = math.ceil(max(word_counts) / 200) * 200
    else:
        max_bin = 0

    interval_stats = {}
    for c in word_counts:
        lower = (c // 200) * 200
        upper = lower + 200
        key = f"{lower}-{upper}"
        interval_stats[key] = interval_stats.get(key, 0) + 1

    pd.DataFrame(interval_stats.items(), columns=["字数区间", "选题数"]).to_excel(interval_path, index=False)
    return interval_stats


# Topic Name Generation — Requires subsequent manual selection of suitable topic names
def process_topic_videos(max_count=9):
    excel_rows = []
    topic_videos_file = os.path.join(script_dir, "../program_data/rl", "topic_videos.json")
    output_json_file = os.path.join(script_dir, "../program_data/rl", "new_topic_videos_test.json")
    output_excel_file = os.path.join(script_dir, "../program_data/rl", "new_topic_videos_test_10.xlsx")
    
    # Skip the topics that have already been generated
    topic_chosen_path1 = os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_chosen_100_20250918.xlsx")
    df_chosen1 = pd.read_excel(topic_chosen_path1)
    topics_pass1 = df_chosen1["选题名称"].tolist()

    topic_chosen_path2 = os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_chosen_8_20250919.xlsx")
    df_chosen2 = pd.read_excel(topic_chosen_path2)
    topics_pass2 = df_chosen2["选题名称"].tolist()

    topic_chosen_path3 = os.path.join(script_dir, "../program_data/rl", "new_topic_videos_RM_train.xlsx")
    df_chosen3 = pd.read_excel(topic_chosen_path3)
    topics_pass3 = df_chosen3["原选题名称"].tolist()

    topic_chosen_path5 = os.path.join(script_dir, "../program_data/rl", "new_topic_videos_test.xlsx")
    df_chosen5 = pd.read_excel(topic_chosen_path5)
    topics_pass5 = df_chosen5["原选题名称"].tolist()

    topic_chosen_path6 = os.path.join(script_dir, "../program_data/rl", "new_topic_videos_rl.xlsx")
    df_chosen6 = pd.read_excel(topic_chosen_path6)
    topics_pass6 = df_chosen6["原选题名称"].tolist()

    # Read all selected topics
    with open(topic_videos_file, "r", encoding="utf-8") as f:
        all_topics = json.load(f)

    random.shuffle(all_topics)

    if os.path.exists(output_json_file):
        with open(output_json_file, "r", encoding="utf-8") as f:
            processed_topics = json.load(f)
        processed_titles = set(t.get("showed_title") for t in processed_topics)
    else:
        processed_topics = []
        processed_titles = set()
    
    if os.path.exists(output_excel_file):
        df_excel = pd.read_excel(output_excel_file)
        excel_rows = df_excel.to_dict(orient="records")
        topics_pass4 = df_excel["原选题名称"].tolist()
    else:
        excel_rows = []
        topics_pass4 = []  

    
    bins = [(i, i + 100) for i in range(100, 1000, 100)]
    quota_per_bin = 1 
    bin_counts = {b: 0 for b in bins}
    bin_pbars = {
        b: tqdm(total=quota_per_bin, desc=f"interval {b[0]}-{b[1]}", position=i)
        for i, b in enumerate(bins)
    }

    total_generated = 0
    total_pass_used = 0

    for topic in tqdm(all_topics, desc="Overall progress", position=len(bins)):
        if total_generated >= max_count:
            break

        showed_title = topic.get("showed_title", "")
        if showed_title in topics_pass1 or showed_title in topics_pass2 or showed_title in topics_pass3 or showed_title in topics_pass4 or showed_title in topics_pass5 or showed_title in topics_pass6:
            total_pass_used +=1
            continue

        videos = topic.get("videos", [])
        if len(videos) != 1:
            continue

        content = videos[0].get("audio_asr_content", "")
        content_len = len(content)
        if not (100 <= content_len <= 1000):
            continue

        for bin_min, bin_max in bins:
            if bin_min <= content_len < bin_max:
                if bin_counts[(bin_min, bin_max)] >= quota_per_bin:
                    break

                prompt = simple_generate_topic_prompt(content)
                try:
                    _, response, _ = asyncio.run(
                        call_deepseek_doubao_async(prompt, "doubao_seed_1.6_thinking")
                    )
                    new_topic_name = json.loads(response).get("选题名称", "")
                except Exception as e:
                    print(f"Failed to generate topic name: {e}")
                    new_topic_name = ""

                new_topic = topic.copy()
                new_topic["showed_title"] = new_topic_name
                processed_topics.append(new_topic)
                with open(output_json_file, "w", encoding="utf-8") as f:
                    json.dump(processed_topics, f, ensure_ascii=False, indent=2)

                excel_rows.append({
                    "原选题名称": showed_title,
                    "文案内容": content,
                    "字数": content_len,
                    "新选题名称": new_topic_name,
                    "区间": f"{bin_min}-{bin_max}"
                })
                pd.DataFrame(excel_rows).to_excel(output_excel_file, index=False)

                bin_counts[(bin_min, bin_max)] += 1
                bin_pbars[(bin_min, bin_max)].update(1)

                total_generated = sum(bin_counts.values())
                processed_titles.add(showed_title)

                if total_generated % 10 == 0:
                    print(f"Current total generation:{total_generated}/{max_count}")

                break

    for pbar in bin_pbars.values():
        pbar.close()


# Topic Name Generation (Multi-process Batch) — Requiring Manual Selection of Suitable Topic Names Subsequently
async def process_topic_videos_async(max_count=2250):
    excel_rows = []
    topic_videos_file = os.path.join(script_dir, "../program_data/rl", "topic_videos.json")
    output_json_file = os.path.join(script_dir, "../program_data/rl", "new_topic_videos_rl.json")
    output_excel_file = os.path.join(script_dir, "../program_data/rl", "new_topic_videos_rl.xlsx")

    def load_pass_titles(path, col):
        if os.path.exists(path):
            return pd.read_excel(path)[col].tolist()
        return []

    topics_pass1 = load_pass_titles(
        os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_chosen_100_20250918.xlsx"),
        "选题名称"
    )
    topics_pass2 = load_pass_titles(
        os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_chosen_8_20250919.xlsx"),
        "选题名称"
    )
    topics_pass3 = load_pass_titles(
        os.path.join(script_dir, "../program_data/rl", "new_topic_videos_RM_train.xlsx"),
        "原选题名称"
    )
    topics_pass4 = load_pass_titles(
        os.path.join(script_dir, "../program_data/rl", "new_topic_videos_test.xlsx"),
        "原选题名称"
    )

    with open(topic_videos_file, "r", encoding="utf-8") as f:
        all_topics = json.load(f)

    random.shuffle(all_topics)

    if os.path.exists(output_json_file):
        with open(output_json_file, "r", encoding="utf-8") as f:
            processed_topics = json.load(f)
    else:
        processed_topics = []

    processed_titles = set(t["showed_title"] for t in processed_topics)

    if os.path.exists(output_excel_file):
        excel_rows = pd.read_excel(output_excel_file).to_dict(orient="records")
        topics_pass5 = [x["原选题名称"] for x in excel_rows]
    else:
        excel_rows = []
        topics_pass5 = []

    all_pass_titles = set(topics_pass1 + topics_pass2 + topics_pass3 + topics_pass4 + topics_pass5)

    bins = [(i, i + 100) for i in range(100, 1000, 100)]
    quota_per_bin = 250
    bin_counts = defaultdict(int)
    bin_pbars = {b: tqdm(total=quota_per_bin, desc=f"{b[0]}-{b[1]}", position=i) for i, b in enumerate(bins)}

    total_pass_used = 0
    semaphore = asyncio.Semaphore(30)

    lock = asyncio.Lock()  

    async def generate_one(topic):
        nonlocal total_pass_used

        showed_title = topic.get("showed_title", "")

        if showed_title in all_pass_titles or showed_title in processed_titles:
            total_pass_used += 1
            return

        videos = topic.get("videos", [])
        if len(videos) < 1:
            return

        content = videos[0].get("audio_asr_content", "")
        content_len = len(content)

        bin_range = None
        for bmin, bmax in bins:
            if bmin <= content_len < bmax and bin_counts[(bmin, bmax)] < quota_per_bin:
                bin_range = (bmin, bmax)
                break

        if not bin_range:
            return

        async with semaphore:
            prompt = simple_generate_topic_prompt(content)
            try:
                _, response, _ = await call_deepseek_doubao_async(prompt, "doubao_seed_1.6_thinking")
                new_title = json.loads(response).get("选题名称", "")
            except Exception as e:
                print("Failed to generation:", e)
                return

        async with lock:
            if bin_counts[bin_range] >= quota_per_bin:
                return

            new_topic = topic.copy()
            new_topic["showed_title"] = new_title
            processed_topics.append(new_topic)
            processed_titles.add(showed_title)
            bin_counts[bin_range] += 1

            excel_rows.append({
                "原选题名称": showed_title,
                "文案内容": content,
                "字数": content_len,
                "新选题名称": new_title,
                "区间": f"{bin_range[0]}-{bin_range[1]}"
            })

            with open(output_json_file, "w", encoding="utf-8") as f:
                json.dump(processed_topics, f, ensure_ascii=False, indent=2)

            pd.DataFrame(excel_rows).to_excel(output_excel_file, index=False)

            bin_pbars[bin_range].update(1)

    tasks = []

    for topic in all_topics:
        if sum(bin_counts.values()) >= max_count:
            break

        tasks.append(asyncio.create_task(generate_one(topic)))

    await asyncio.gather(*tasks)

    for pbar in bin_pbars.values():
        pbar.close()


# 【RL Test】Randomly generate word counts for RL topics: 280/450/700
def rl_filled_zishu():
    input_excel = os.path.join(script_dir, "../program_data/rl/data_rl", "topic_chosen_1815_RL_train.xlsx")
    output_excel = os.path.join(script_dir, "../program_data/rl/data_rl", "topic_chosen_1815_RL_train_filled.xlsx")

    choices = [280, 450, 700]
    df = pd.read_excel(input_excel)
    column_name = "字数"
    df[column_name] = df[column_name].apply(
        lambda x: random.choice(choices) if pd.isna(x) else x
    )
    df.to_excel(output_excel, index=False)

    print("Filling complete! New file saved to:", output_excel)


# 【RL Test】Convert RL Test data into JSON format
def RL_test_to_josn():
    excel_path = os.path.join(
        script_dir,
        "../program_data/rl/data_rl",
        "topic_chosen_100_RL_test.xlsx"
    )

    json_path = os.path.join(
        script_dir,
        "../program_data/rl/data_rl",
        "topic_chosen_100_RL_test.json"
    )

    df = pd.read_excel(excel_path)

    required_cols = {"选题", "字数"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Excel must contain the columns {required_cols}, with the actual columns being {df.columns.tolist()}.")

    data = [
        [str(row["选题"]), int(row["字数"])]
        for _, row in df.iterrows()
        if pd.notna(row["选题"]) and pd.notna(row["字数"])
    ]

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# 【RM Train】Generate six LLM-based text copywriting for subsequent pairwise pair construction
def augment_content_multimodel(aug_cnt=9):
    topic_videos_file = os.path.join(script_dir, "../program_data/rl", "topic_videos.json")
    with open(topic_videos_file, 'r', encoding="utf-8") as reader:
        topic_videos = json.load(reader)

    topic_videos_file = os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_videos_augment_multimodel.jsonl")
    already_aug_topic_title = set()
    if os.path.exists(topic_videos_file):
        with jsonlines.open(topic_videos_file, 'r') as reader:
            for item in reader:
                already_aug_topic_title.add(item["showed_title"])


    topic_chosen_path = os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_chosen_8_20250919.xlsx")
    df_chosen = pd.read_excel(topic_chosen_path)
    topics = df_chosen["选题名称"].tolist()
    logger.info(f"Total topics: {len(topics)}")
    logger.info(f"Topics for generating copy: {topics}")
    logger.info("Commencing LLM-assisted topic copy generation")

    writer = jsonlines.open(topic_videos_file, 'a', flush=True)

    model_calls = [
        {"name": "DeepSeek-V3.1", "func": lambda prompt: asyncio.run(call_deepseek_doubao_async(prompt, "DeepSeek-V3.1"))[1], "source_id": -1},
        {"name": "Qwen3-235B-A22B-Instruct-2507", "func": lambda prompt: [res for res in call_ali_model(prompt, model_name="qwen3-235b-a22b-instruct-2507")][0][1], "source_id": -2},
        {"name": "Qwen3-32B(Thinking)", "func": lambda prompt: req_qwen3(prompt)[1], "source_id": -3},
        {"name": "kimi-k2-0905-preview", "func": lambda prompt: get_llm_wrapper(prompt, "your_api_url_here", "moonshot", "kimi-k2-0905-preview",top_p=0.8,max_tokens=4000), "source_id": -4}, # you need to change your api url here
        {"name": "qwen2.5-32b-instruct", "func": lambda prompt: get_llm_wrapper(prompt, "your_api_url_here", "idea", "Qwen2-72B-Instruct",top_p=0.8,max_tokens=4000), "source_id": -5}, # you need to change your api url here
        {"name": "gpt-4o", "func": lambda prompt: get_llm_wrapper(prompt, "your_api_url_here", "openai", "gpt-4o",top_p=0.8,max_tokens=4000), "source_id": -6}, # you need to change your api url here
    ]

    augmented = 0
    num_augmented = 0
    correct = 0
    result_lists = []
    for idx, one_topic in enumerate(tqdm(topic_videos)):
        topic_title = one_topic["showed_title"]
        if topic_title not in topics:
            continue

        if topic_title in already_aug_topic_title:
            continue

        if len(one_topic["videos"]) != 1:
            continue

        video = one_topic["videos"][0]
        content_len = len(video.get("audio_asr_content", ""))

        if content_len > 800 or video.get("similarity", 0) < 0.8:
            continue

        if augmented >= aug_cnt:
            break

        content_to_use = video["audio_asr_content"]

        if random.random() < 0.7:
            correct += 1
            correct_prompt = f"""请对下面这篇文章进行检查，纠正文章中的错别字、标点符号错误，除此之外不要改变任何内容。只输出纠正后的文章，不要返回其他内容。

            {content_to_use}
            """
            try:
                corrected_content = get_llm_wrapper(correct_prompt, "your_api_url_here", "moonshot", "kimi-k2-0905-preview",top_p=0.8,max_tokens=4000) # replace your api key here
                content_to_use = corrected_content.strip()
            except:
                pass
        
        result_lists.append({
            "选题": topic_title,
            "使用的prompt": "None",
            "model_name": "None",
            "文案": content_to_use,
            "相关文章":"None",
            "目标字数":len(content_to_use),
            "实际字数": len(content_to_use),
            "字数差距": 0,
        })

        related_articles = request_web_search(topic_title)
        if len(related_articles) == 0:
            related_article = "[]"
        else:
            text = related_articles[0].get("main_text", "")
            related_article = text[:5000]
        content_length = len(content_to_use)

        prompt1 = simple_prompt(topic_title, content_length)
        prompt2 = complex_prompt(topic_title, content_length)
        prompt3 = distill_article_prompt_article(topic_title, content_length, related_article)
        prompt_list = [prompt1, prompt2, prompt3]

        prompt_text = prompt_list[augmented % len(prompt_list)]
        tqdm.write(f"Generating the {augmented + 1}/{aug_cnt}th topic: {topic_title}, Target length: {content_length} ")

        max_retries = 3    
        retry_delay = 2     

        for model in model_calls:
            content = ""    
            for attempt in range(1, max_retries + 1):
                try:
                    response = model["func"](prompt_text)
                    cleaned = response.strip()
                    if cleaned.startswith("```json"):
                        cleaned = cleaned.removeprefix("```json").strip()
                    if cleaned.endswith("```"):
                        cleaned = cleaned.removesuffix("```").strip()
                    result = json.loads(cleaned)
                    content = result.get("文案内容", "").strip()
                    break   
                except Exception as e:
                    if attempt < max_retries:
                        time.sleep(retry_delay)   
                    else:
                        logger.info(f"Model {model["name"]} encountered multiple failures during the generation of topic {topic_title} and has been abandoned.\n")

            if isinstance(content, str) and len(content) > 0:
                num_augmented += 1
                one_topic["videos"].append({
                    "source_id": model["source_id"],
                    "generated_title": "",
                    "interaction_cnt": -1000000,
                    "similarity": 1.0,
                    "audio_asr_content": content,
                    "target_length": content_length,
                })
                
                result_lists.append({
                "选题": topic_title,
                "使用的prompt": prompt_text,
                "model_name": model["name"],
                "文案": content,
                "相关文章":related_article if augmented % len(prompt_list) == 2 else "",
                "目标字数":content_length,
                "实际字数": len(content),
                "字数差距": len(content) - content_length
                })

        try:
            writer.write(one_topic)
        except:
            continue

        augmented += 1

    df = pd.DataFrame(result_lists)
    df.to_excel(os.path.join(script_dir, "../program_data/rl/data_20250912","topics_videos_augment_multimodel2.xlsx"), index=False)


    writer.close()
    logger.info(f'Augmented content completed. A total of {augmented} topics supplemented. {correct} topics corrected for typos. Generated {num_augmented} pieces of copy. \n\n')


# 【RM Train】Generate six LLM-based text copywriting for subsequent pairwise pair construction (Multi-process Batch) 
def augment_content_multimodel_batch(aug_cnt=10):
    """
    Concurrent processing: 20 topics processed concurrently at any given time (each topic internally calls all models in sequence)
    """
    topic_videos_path = os.path.join(script_dir, "../program_data/rl", "new_topic_videos.json")
    with open(topic_videos_path, 'r', encoding="utf-8") as reader:
        topic_videos = json.load(reader)

    out_jsonl = os.path.join(script_dir, "../program_data/rl/data_20251028", "topic_videos_augment_multimodel.jsonl")
    already_aug_topic_title = set()
    if os.path.exists(out_jsonl):
        with jsonlines.open(out_jsonl, 'r') as reader:
            for item in reader:
                already_aug_topic_title.add(item["showed_title"])

    topic_chosen_path = os.path.join(script_dir, "../program_data/rl/data_20251028", "topic_chosen_900_20251028.xlsx")
    df_chosen = pd.read_excel(topic_chosen_path)
    topics = df_chosen["新选题名称"].tolist()

    writer = jsonlines.open(out_jsonl, 'a', flush=True)

    model_calls = [
        {"name": "DeepSeek-V3.1", "func": lambda prompt: asyncio.run(call_deepseek_doubao_async(prompt, "DeepSeek-V3.1"))[1], "source_id": -1},
        {"name": "Qwen3-235B-A22B-Instruct-2507", "func": lambda prompt: [res for res in call_ali_model(prompt, model_name="qwen3-235b-a22b-instruct-2507")][0][1], "source_id": -2},
        {"name": "Qwen3-32B(Thinking)", "func": lambda prompt: req_qwen3(prompt)[1], "source_id": -3},
        {"name": "kimi-k2-0905-preview", "func": lambda prompt: get_llm_wrapper(prompt, "your_api_url_here", "moonshot", "kimi-k2-0905-preview",top_p=0.8,max_tokens=4000), "source_id": -4}, # you need to change your api url here
        {"name": "qwen2.5-32b-instruct", "func": lambda prompt: get_llm_wrapper(prompt, "your_api_url_here", "idea", "Qwen2-72B-Instruct",top_p=0.8,max_tokens=4000), "source_id": -5}, # you need to change your api url here
        {"name": "gpt-4o", "func": lambda prompt: get_llm_wrapper(prompt, "your_api_url_here", "openai", "gpt-4o",top_p=0.8,max_tokens=4000), "source_id": -6}, # you need to change your api url here
    ]

    result_lists = []
    topics_to_augment = []

    sim_unchosen = 0
    already_unchosen = 0

    # ==== Step 1: Filter out the topics to be enhanced ====
    for one_topic in topic_videos:
        topic_title = one_topic["showed_title"]
        if topic_title not in topics:
            continue
        if topic_title in already_aug_topic_title:
            already_unchosen += 1
            continue
        if len(one_topic["videos"]) != 1:
            continue

        video = one_topic["videos"][0]
        if len(video.get("audio_asr_content", "")) > 1000 and len(video.get("audio_asr_content", "")) < 100:
            continue

        topics_to_augment.append(one_topic)
        if len(topics_to_augment) >= aug_cnt:
            break

    logger.info(f"{already_unchosen} topics have already been enhanced; skip.")
    logger.info(f"A total of {len(topics_to_augment)} topics have been selected for augmentation.")

    # ==== Step 2: Define the task for asynchronously processing individual topics ====
    async def process_one_topic(one_topic):
        topic_title = one_topic["showed_title"]
        video = one_topic["videos"][0]
        content_to_use = video["audio_asr_content"]
        content_len = len(content_to_use)

        if random.random() < 0.7:
            correct_prompt = f"""请对下面这篇文章进行检查，纠正文章中的错别字、标点符号错误，除此之外不要改变任何内容。只输出纠正后的文章，不要返回其他内容。

{content_to_use}
"""
            try:
                corrected_content = await asyncio.to_thread(
                    get_llm_wrapper,
                    correct_prompt,
                    "your_api_url_here", # you need to change your api url here
                    "moonshot",
                    "kimi-k2-0905-preview",
                    0.8,
                    4000,
                )
                content_to_use = corrected_content.strip()
            except Exception as e:
                logger.info(f"Failed：{e}")

        result_lists.append({
            "选题": topic_title,
            "使用的prompt": "None",
            "model_name": "None",
            "文案": content_to_use,
            "相关文章": "None",
            "目标字数": len(content_to_use),
            "实际字数": len(content_to_use),
            "字数差距": 0,
        })

        # --- Search for related articles ---
        related_articles = request_web_search(topic_title)
        if len(related_articles) == 0:
            related_article = "[]"
        else:
            related_article = related_articles[0].get("main_text", "")[:5000]

        # --- prompt ---
        content_length = len(content_to_use)
        prompt1 = simple_prompt(topic_title, content_length)
        prompt2 = complex_prompt(topic_title, content_length)
        prompt3 = distill_article_prompt_article(topic_title, content_length, related_article)
        prompt_text = [prompt1, prompt2, prompt3][random.randint(0, 2)]


        for model in model_calls:
            for attempt in range(3):
                try:
                    resp = await asyncio.to_thread(model["func"], prompt_text)
                    cleaned = str(resp).strip()
                    if cleaned.startswith("```json"):
                        cleaned = cleaned.removeprefix("```json").strip()
                    if cleaned.endswith("```"):
                        cleaned = cleaned.removesuffix("```").strip()
                    try:
                        result = json.loads(cleaned)
                        content = result.get("文案内容", "").strip()
                    except json.JSONDecodeError:
                        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                        if match:
                            try:
                                result = json.loads(match.group())
                                content = result.get("文案内容", "").strip()
                            except:
                                content = ""
                        else:
                            content = ""

                    if content:
                        one_topic["videos"].append({
                            "source_id": model["source_id"],
                            "generated_title": "",
                            "interaction_cnt": -1000000,
                            "similarity": 1.0,
                            "audio_asr_content": content,
                            "target_length": content_length,
                        })
                        result_lists.append({
                            "选题": topic_title,
                            "使用的prompt": prompt_text,
                            "model_name": model["name"],
                            "文案": content,
                            "相关文章": related_article,
                            "目标字数": content_length,
                            "实际字数": len(content),
                            "字数差距": len(content) - content_length,
                        })
                    break
                except Exception as e:
                    logger.info(f"Model {model['name']} invocation failed (on the {attempt+1} attempt):{e}")
                    await asyncio.sleep(2)

        try:
            await asyncio.to_thread(writer.write, one_topic)
        except Exception as e:
            logger.info(f"Error occurred while writing to jsonl:{e}")

    # ==== Step 3: Execute in batches concurrently ====
    async def run_batches():
        batch_size = 20
        for i in range(0, len(topics_to_augment), batch_size):
            batch = topics_to_augment[i:i + batch_size]
            await asyncio.gather(*[process_one_topic(t) for t in batch])

    asyncio.run(run_batches())

    # ==== Step 4: Save results ====
    out_excel = os.path.join(script_dir, "../program_data/rl/data_20251028", "topics_videos_augment_multimodel.xlsx")

    if os.path.exists(out_excel):
        try:
            df_existing = pd.read_excel(out_excel)
        except Exception as e:
            df_existing = pd.DataFrame()
    else:
        df_existing = pd.DataFrame()

    df_new = pd.DataFrame(result_lists)
    df_combined = pd.concat([df_existing, df_new], ignore_index=True)

    import re
    def clean_illegal_excel_chars(text):
        if not isinstance(text, str):
            return text
        text = re.sub(r'[\ud800-\udfff]', '', text)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)  
        return text

    try:
        df_combined.to_excel(out_excel, index=False)
    except Exception as e:
        df_combined = df_combined.applymap(clean_illegal_excel_chars)
        df_combined.to_excel(out_excel, index=False, engine='openpyxl')

    writer.close()



# 【RM Train/Test】Evaluate using three large models and save to a JSONL file.
def evaluate_topic_videos():
    import asyncio

    def eval_one_video(topic_title: str, video: dict) -> dict:
        import re, asyncio

        content = video.get("audio_asr_content", "").strip()
        content = re.sub(r'【[^】]*】', '', content)
        content = re.sub(r'（[^）]*）', '', content)

        prompt = eval_prompt(topic_title, content)

        # Qwen3
        try:
            qwen_content = ""
            for result in call_ali_model(
                prompt,
                model_name="qwen3-235b-a22b-thinking-2507",
                temperature=0.6,
                top_p=0.9
            ):
                _, qwen_content = result
        except Exception as e:
            print(f"Qwen3 Failed: {e}")
            qwen_content = ""

        # GPT-5
        try:
            _, gpt_content, _ = asyncio.run(call_openai_model_async(prompt, "gpt-5"))
        except Exception as e:
            print(f"GPT-5 Failed: {e}")
            gpt_content = ""

        # Doubao
        try:
            _, doubao_content, _ = asyncio.run(call_deepseek_doubao_async(prompt, "doubao_seed_1.6_thinking"))
        except Exception as e:
            print(f"Doubao Failed: {e}")
            doubao_content = ""

        return {
            "source_id": video.get("source_id"),
            "audio_asr_content": content,
            "target_length": video.get("target_length", -1),
            "eval_results": {
                "qwen3": qwen_content,
                "gpt5": gpt_content,
                "doubao": doubao_content
            }
        }


    
    input_file = os.path.join(script_dir, "../program_data/rl/data_20250912","topic_videos_augment_multimodel.jsonl")
    with open(input_file, "r", encoding="utf-8") as f:
        topics = [json.loads(line) for line in f]

    output_file = os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_videos_eval.jsonl")

    already_titles = set()
    if os.path.exists(output_file):
        with jsonlines.open(output_file, "r") as reader:
            for item in reader:
                already_titles.add(item.get("showed_title", ""))

    writer = jsonlines.open(output_file, 'a', flush=True)

    logger.info("Begin evaluating copy using Doubao, Qwen3, and GPT-5.")

    
    for topic in tqdm(topics, desc="Processing topics"):
        topic_title = topic.get("showed_title", "")
        if not topic_title or topic_title in already_titles:
            continue  

        videos = topic.get("videos", [])
        topic_result = {
            "showed_title": topic_title,
            "videos": []
        }

        for video in videos:
            video_res = eval_one_video(topic_title, video)
            topic_result["videos"].append(video_res)

        writer.write(topic_result)


# 【RM Train/Test】Evaluate using three large models and save to a JSONL file. (Multi-process Batch) 
def evaluate_topic_videos_batch():
    import re
    async def safe_call_qwen3(prompt, retries=3):
        loop = asyncio.get_running_loop()
        for attempt in range(retries):
            try:
                results = await loop.run_in_executor(
                    None,
                    lambda: list(call_ali_model(
                        prompt,
                        model_name="qwen3-235b-a22b-thinking-2507",
                        temperature=0.6,
                        top_p=0.9
                    ))
                )
                _, qwen_content = results[-1]
                return qwen_content
            except Exception as e:
                print(f"Qwen3 invocation failed ({attempt+1}th attempt):{e}")
        return ""

    async def eval_one_video_async(topic_title: str, video: dict) -> dict:
        content = video.get("audio_asr_content", "").strip()
        content = re.sub(r'【[^】]*】', '', content)
        content = re.sub(r'（[^）]*）', '', content)
        prompt = eval_prompt(topic_title, content)

        try:
            logger.info(f"Processing the video in topic {topic_title} source_id={video.get("source_id")} target_length={video.get("target_length", -1)}")
        except Exception:
            pass

        if not content:
            print(f"[WARN] Video source_id= {video.get('source_id')} has empty caption, skipping model evaluation")
            return {
                "source_id": video.get("source_id"),
                "audio_asr_content": content,
                "target_length": video.get("target_length", -1),
                "eval_results": {
                    "qwen3": "",
                    "gpt5": "",
                    "doubao": ""
                }
            }

        # Qwen3
        qwen_content = await safe_call_qwen3(prompt)

        # GPT-5
        gpt_content = ""
        for attempt in range(3):
            try:
                _, gpt_content, _ = await call_openai_model_async(prompt, "gpt-5-mini", timeout_s=3600)
                if not gpt_content:
                    print("[WARN] GPT-5 returned an empty result")
                break
            except Exception as e:
                print(f"GPT-5 call failed ({attempt+1}th attempt):{e}")
                gpt_content = ""

        # Doubao
        doubao_content = ""
        for attempt in range(3):
            try:
                if not doubao_content:
                    print("[WARN] Doubao returned an empty result")
                break
            except Exception as e:
                print(f"Doubao call failed {attempt+1}th attempt): {e}")
                doubao_content = ""

        return {
            "source_id": video.get("source_id"),
            "audio_asr_content": content,
            "target_length": video.get("target_length", -1),
            "eval_results": {
                "qwen3": qwen_content,
                "gpt5": gpt_content,
                "doubao": doubao_content
            }
        }

    async def eval_one_topic_async(semaphore, topic):
        async with semaphore:
            topic_title = topic.get("showed_title", "")
            if not topic_title or topic_title in already_titles:
                return None
            videos = topic.get("videos", [])

            try:
                logger.info(f"Commencing topic processing: {topic_title} ({len(videos)} videos)")
            except Exception:
                pass


            topic_result = {
                "showed_title": topic_title,
                "videos": []
            }

            video_semaphore = asyncio.Semaphore(7)

            async def eval_video_with_sem(video):
                async with video_semaphore:
                    return await eval_one_video_async(topic_title, video)

            video_tasks = [eval_video_with_sem(video) for video in videos]
            for f in asyncio.as_completed(video_tasks):
                video_res = await f
                topic_result["videos"].append(video_res)

            writer.write(topic_result)
            try:
                logger.info(f"Completed topic selection: {topic_title} (Number of videos processed: {len(topic_result["videos"])})")
            except Exception:
                pass

            return topic_result
            

    async def main_async():
        semaphore = asyncio.Semaphore(5)  
        tasks = [eval_one_topic_async(semaphore, topic) for topic in topics]

        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Processing topics"):
            await f

    
    input_file = os.path.join(script_dir, "../program_data/rl/data_20251203","test_topic_videos_augment_multimodel.jsonl")
    with open(input_file, "r", encoding="utf-8") as f:
        topics = [json.loads(line) for line in f]

    output_file = os.path.join(script_dir, "../program_data/rl/data_20251203", "test_topic_videos_eval.jsonl")
    

    already_titles = set()
    if os.path.exists(output_file):
        with jsonlines.open(output_file, "r") as reader:
            for item in reader:
                already_titles.add(item.get("showed_title", ""))

    writer = jsonlines.open(output_file, 'a', flush=True)
    asyncio.run(main_async())
    writer.close()



# 【RM Train/Test】Extract dimensions from JSONL files and write them into Excel files in wide file.
def jsonl_to_excel_flat(jsonl_file: str, excel_file: str):
    rows = []
    all_dims = set() 

    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            topic = json.loads(line)
            for video in topic.get("videos", []):
                eval_results = video.get("eval_results", {})
                for model_name, eval_data in eval_results.items():
                    if isinstance(eval_data, str):
                        eval_data = eval_data.strip()
                    dims = re.findall(r'"评估维度名称"\s*:\s*"([^"]+)"', eval_data or "")
                    all_dims.update(dims)

    all_dims = sorted(all_dims)

    if len(all_dims) != 14:
        print("Warning: The number of dimensions does not equal 14; there may be redundant or missing dimensions. Please verify!")
        all_dims = ['主题明确', '信息量', '创意性', '口语化', '合规', '场景细节', '富有情感', '开头有吸引力', '有结构', '朗朗上口', '结尾互动', '运用修辞手法', '选题相关', '逻辑清晰']
        print("The use of the preset dimension list has been enforced:", all_dims)


    invalid_eval_count = 0
    invalid_records = []

    nonstring_eval_count = 0
    nonstring_records = []

    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            topic = json.loads(line)
            topic_title = topic.get("showed_title", "")
            for video in topic.get("videos", []):
                source_id = video.get("source_id", "")
                audio_asr_content = video.get("audio_asr_content", "")
                eval_results = video.get("eval_results", {})
                if source_id > 0:
                    target_length = len(audio_asr_content)
                else:
                    target_length = video.get("target_length", -1)

                for model_name, eval_data in eval_results.items():
                    
                    row = {
                        "选题": topic_title,
                        "source_id": source_id,
                        "模型": model_name,
                        "文案内容": audio_asr_content,
                        "目标字数": target_length,
                        "实际字数": len(audio_asr_content),
                        "偏差比例": abs((len(audio_asr_content) - target_length) / max(1, target_length)) if target_length is not None and target_length > 0 else None
                    }

                    for dim in all_dims:
                        row[f"{dim}_等级"] = ""
                        row[f"{dim}_评估意见"] = ""

                    if isinstance(eval_data, str):
                        eval_data = eval_data.strip()
                        pattern = re.compile(
                            r'\{\s*"评估维度名称"\s*:\s*"([^"]+)"\s*,\s*"等级"\s*:\s*"([^"]+)"\s*,\s*"评估意见"\s*:\s*"([^"]*?)"\s*\}', 
                            re.DOTALL
                        )
                        matches = pattern.findall(eval_data)

                        if matches:
                            for dim_name, level, comment in matches:
                                if dim_name in all_dims:
                                    row[f"{dim_name}_等级"] = level
                                    row[f"{dim_name}_评估意见"] = comment.replace("\\n", " ").replace('\\"', '"')
                        else:
                            invalid_eval_count += 1
                            preview = eval_data[:120].replace("\n", " ")
                            invalid_records.append({
                                "选题": topic_title,
                                "模型": model_name,
                                "source_id": source_id,
                                "文案内容": audio_asr_content,
                                "原始内容": preview
                            })
                            logger.warning(
                                f"Unable to parse evaluation results ({invalid_eval_count}th entry) "
                                f"Topic: {topic_title}, Model: {model_name}] Content: {preview}"
                            )
                    else:
                        nonstring_eval_count += 1
                        nonstring_records.append({
                            "选题": topic_title,
                            "模型": model_name,
                            "source_id": source_id,
                            "eval_data_type": str(type(eval_data)),
                            "eval_data_preview": str(eval_data)[:200],
                            "文案内容": audio_asr_content[:60]
                        })
                        logger.warning(
                            f"Non-string eval_data (item {nonstring_eval_count}) "
                            f"Topic: {topic_title}, Model: {model_name}, Type: {type(eval_data)}"
                        )

                    rows.append(row)
                    

    df = pd.DataFrame(rows)
    df.to_excel(excel_file, index=False)

    if invalid_eval_count > 0:
        invalid_df = pd.DataFrame(invalid_records)
        invalid_file = os.path.join(os.path.dirname(excel_file), "invalid_eval_data.xlsx")
        invalid_df.to_excel(invalid_file, index=False)
        logger.warning(f"A total of {invalid_eval_count} unresolvable evaluation results have been detected and saved to: {invalid_file}")
    else:
        logger.info("All assessment results conform to the standard format.")


    if nonstring_eval_count > 0:
        nonstring_df = pd.DataFrame(nonstring_records)
        nonstring_file = os.path.join(os.path.dirname(excel_file), "nonstring_eval_data.xlsx")
        nonstring_df.to_excel(nonstring_file, index=False)
        logger.warning(f"A total of {nonstring_eval_count} instances of non-string eval_data have been detected and saved to: {nonstring_file}")
    else:
        logger.info("All eval_data are of string type.")


# 【RM Train/Test】Calculate scores from the wide file to produce the scored file, along with rankings to generate the summary file.
def score_topic_videos_process_missing_wide(input_file: str, output_file: str = None, summary_file: str = None):
    if output_file is None:
        if input_file.lower().endswith(".xlsx"):
            output_file = input_file[:-5] + "_scored.xlsx"
        else:
            output_file = input_file + "_scored.xlsx"
    
    if summary_file is None:
        if input_file.lower().endswith(".xlsx"):
            summary_file = input_file[:-5] + "_summary.xlsx"
        else:
            summary_file = input_file + "_summary.xlsx"

    if input_file.lower().endswith(".xlsx"):
        missing_file = input_file[:-5] + "_missing.xlsx"
    else:
        missing_file = input_file + "_missing.xlsx"

    high = ["选题相关", "主题明确", "开头有吸引力", "结尾互动", "逻辑清晰", "口语化", "有结构", "朗朗上口"] 
    middle = ["合规", "信息量", "运用修辞手法", "创意性", "偏差比例"]
    low = ["富有情感", "场景细节"]

    weights = {**{d: 0.3 for d in high},
               **{d: 0.2 for d in middle},
               **{d: 0.1 for d in low}}

    df = pd.read_excel(input_file)

    source_map = {
        -1: "DeepSeek-V3.1",
        -2: "qwen3-235b-a22b-instruct-2507",
        -3: "Qwen3-32B(Thinking)",
        -4: "kimi-k2-0905-preview",
        -5: "qwen2.5-32b-instruct",
        -6: "gpt-4o"
    }

    df["生成文案模型"] = df["source_id"].map(source_map).fillna("数据库")

   
    all_dims = ['主题明确', '信息量', '创意性', '口语化', '合规', '场景细节', '富有情感', '开头有吸引力', '有结构', '朗朗上口', '结尾互动', '运用修辞手法', '选题相关', '逻辑清晰']
    total_missing = 0
    missing_records = []


    def calc_score(row):
        nonlocal total_missing

        valid_count = 0
        total_count = len(all_dims)
        missing_dims = []  

        for dim in all_dims:
            col = f"{dim}_等级"
            val = row.get(col, None)
            if pd.notna(val) and str(val).strip() != "":
                valid_count += 1
            else:
                missing_dims.append(dim)


        content = str(row.get("文案内容", "")).strip()
        if content != "nan":  
            if valid_count < total_count - 4:
                total_missing += 1
                missing_records.append({
                    "选题": row.get("选题", ""),
                    "source_id": row.get("source_id", ""),
                    "模型": row.get("模型", ""),
                    "文案内容": content,
                    "目标字数": row.get("目标字数", ""),
                    "实际字数": row.get("实际字数", ""),
                    "偏差比例": row.get("偏差比例", ""),
                    "非空数量": valid_count,
                    "总数量": total_count,
                    "缺失维度": ", ".join(missing_dims)
                })
                return pd.NA


        score = 0.0
        for dim, w in weights.items():
            if dim == "偏差比例":
                val = row.get("偏差比例", None)
                if pd.notna(val) and float(val) <= 0.15:
                    score += w
                continue
            col = f"{dim}_等级"
            if col in df.columns and str(row.get(col, "")).strip() == "好":
                score += w
        return score


    df["单行得分"] = df.apply(calc_score, axis=1)

    if total_missing > 0:
        logger.warning(f"A total of {total_missing} rows were excluded from scoring due to missing dimension levels.")
        pd.DataFrame(missing_records).to_excel(missing_file, index=False)


    df["三模型平均得分"] = df.groupby(["选题", "文案内容"])["单行得分"].transform("mean")
    df.to_excel(output_file, index=False)


    summary_df = df.groupby(["选题", "文案内容"]).agg({
        "三模型平均得分": "mean",
        "生成文案模型": "first"
    }).reset_index().rename(columns={"三模型平均得分": "总得分"})

    summary_df["排名"] = summary_df.groupby("选题")["总得分"] \
                                   .rank(method="dense", ascending=False).fillna(0).astype(int)

    summary_df = summary_df.sort_values(
        by=["选题", "排名", "文案内容"],
        ascending=[True, True, True]
    ).reset_index(drop=True)

    summary_df.to_excel(summary_file, index=False)



# 【RM Train/Test】Generate Excel file containing pairs
def generate_pair_excel(excel_file, output_file, threshold=0.3):
    df = pd.read_excel(excel_file)
    pair_records = []

    for topic, group in df.groupby('选题'):
        group_sorted = group.sort_values('排名').reset_index(drop=True)
        scores = group_sorted['总得分'].values
        ranks = group_sorted['排名'].values
        contents = group_sorted['文案内容'].values

        n = len(scores)
        for i in range(n):
            score_i = scores[i]
            rank_i = ranks[i]
            content_i = contents[i]
            for j in range(i+1, n):
                score_j = scores[j]
                rank_j = ranks[j]
                content_j = contents[j]
                if round(score_i - score_j, 6) >= threshold:
                    pair_records.append({
                        '选题': topic,
                        'chosen_rank': rank_i,
                        'chosen_score': score_i,
                        'chosen_content': content_i,
                        'rejected_rank': rank_j,
                        'rejected_score': score_j,
                        'rejected_content': content_j,
                        '差值': round(score_i - score_j, 6)
                    })
                    break  

    pair_df = pd.DataFrame(pair_records)
    pair_df.to_excel(output_file, index=False)
    print(f"Excel Path: {output_file}")
    print(f"A total of {len(pair_df)} pairs were generated.")



# 【RM Train】Loading Topic - Length Dictionary
def load_topic_length_dict(length_excel_path):
    df = pd.read_excel(length_excel_path)

    topic2length = {}
    for _, row in df.iterrows():
        topic = str(row["选题名称"]).strip()
        length = int(row["字数"])
        if topic:
            topic2length[topic] = length
    return topic2length

# 【RM Train】Convert the pair data into Alpaca format (llama-factory) and save it as a JSON file. (prompt，chosen，rejected)
def excel_to_alpaca_multi(excel_paths, json_path, topic2length, default_length=300):
    all_records = []

    for excel_path in excel_paths:
        if not os.path.exists(excel_path):
            continue

        df = pd.read_excel(excel_path)

        for _, row in df.iterrows():
            topic = str(row.get("选题", "")).strip()
            chosen = str(row.get("chosen_content", "")).strip()
            rejected = str(row.get("rejected_content", "")).strip()

            if not topic or not chosen or not rejected:
                continue

            content_length = topic2length.get(topic, default_length)
            instruction = f"""请你作为一名自媒体创作者，根据一个选题撰写一篇短视频口播文案,文案长度大约{content_length}字左右.

# 选题
{topic}

## 输出
直接输出一篇满足要求的文案，输出文案本身，不需要标题，不要输出文案之外的任何其它内容。
"""

            all_records.append({
                "instruction": instruction,
                "input": "",
                "chosen": chosen,
                "rejected": rejected
            })

    unique_records = {f"{r['chosen']}||{r['rejected']}": r for r in all_records}
    merged_records = list(unique_records.values())

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(merged_records, f, ensure_ascii=False, indent=2)



def main():
    # Analyse the word count distribution for individual video topics and save these videos and their scripts to Excel.
    topic_videos_file = os.path.join(script_dir, "../program_data/rl", "topic_videos.json")
    output_excel_path = os.path.join(script_dir, "../program_data/rl/data_20250912", "single_video_wordcount.xlsx")
    output_interval_path = os.path.join(script_dir, "../program_data/rl/data_20250912", "single_video_wordcount_intervals.xlsx")
    stats = analyze_single_video_topics(topic_videos_file,
                                excel_path=output_excel_path,
                                interval_path=output_interval_path)
    print(stats)

    # Topic Name Generation (Multi-process Batch) — Requiring Manual Selection of Suitable Topic Names Subsequently
    asyncio.run(process_topic_videos_async()) 

    # 【RM Train】Generate six LLM-based text copywriting for subsequent pairwise pair construction
    # augment_content_multimodel(aug_cnt=7) 
    # # 【RM Train】Generate six LLM-based text copywriting for subsequent pairwise pair construction (Multi-process Batch) 
    augment_content_multimodel_batch(aug_cnt=900)  

    
    # 【RM Train/Test】Evaluate using three large models and save to a JSONL file.
    # evaluate_topic_videos()  
    # 【RM Train/Test】Evaluate using three large models and save to a JSONL file. (Multi-process Batch) 
    evaluate_topic_videos_batch()  


    # 【RM Train/Test】Extract dimensions from JSONL files and write them into Excel files in wide format.
    jsonl_path = os.path.join(script_dir, "../program_data/rl/data_20251203", "test_topic_videos_eval.jsonl")
    excel_path = os.path.join(script_dir, "../program_data/rl/data_20251203", "test_topic_videos_eval_wide.xlsx")
    jsonl_to_excel_flat(jsonl_path, excel_path)


    # 【RM Train/Test】Calculate scores from the wide file to produce the scored file, along with rankings to generate the summary file.
    wide_excel_file = os.path.join(script_dir, "../program_data/rl/data_20251203", "test_topic_videos_eval_wide.xlsx")  
    score_topic_videos_process_missing_wide(wide_excel_file)

    # 【RM Train/Test】Generate Excel file containing pairs
    excel_file = os.path.join(script_dir, "../program_data/rl/data_20251028", "topic_videos_eval_wide_summary.xlsx")
    output_file = os.path.join(script_dir, "../program_data/rl/data_20251028", "topic_videos_pairs_03.xlsx")
    generate_pair_excel(excel_file, output_file, threshold=0.3)

    # 【RM Train】Convert the pair data into Alpaca format (llama-factory) and save it as a JSON file.
    excel_file1 = os.path.join(script_dir, "../program_data/rl/data_20250912", "topic_videos_pairs_03.xlsx")
    excel_file2 = os.path.join(script_dir, "../program_data/rl/data_20251028", "topic_videos_pairs_03.xlsx")
    topic_length_file = os.path.join(script_dir, "../program_data/rl", "topic_chosen_1000_RM_train.xlsx")
    output_json = os.path.join(script_dir, "../program_data/rl/data_20251203", "insurance_merged.json")
    topic2length = load_topic_length_dict(topic_length_file)  # Loading Topic - Length Dictionary
    excel_to_alpaca_multi(
        [excel_file1, excel_file2],
        output_json,
        topic2length,
        default_length=300
    )


    



if __name__ == "__main__":
    
    main()
