# -*- coding:utf-8 -*-
import os
import sys
script_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(script_dir)

import re
import requests
from functools import lru_cache
from transformers import AutoTokenizer
import pandas as pd
from langchain_openai import ChatOpenAI
import datetime
import logging
from typing import List, Dict, Tuple
import random
import traceback
import copy
import json
from tqdm import tqdm

from multi_prompts import RL_generate_nothink_prompt, RL_generate_prompt
from common import call_local_llm


log_dir = os.path.join(os.path.dirname(script_dir), "logs", "insurance")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "eval_insurance.log")
my_format = '%(asctime)s : %(filename)s : %(funcName)s : %(lineno)s : %(levelname)s - %(message)s'
my_datefmt = '%Y-%m-%d %H:%M:%S'
logging.basicConfig(level=logging.INFO, format=my_format, datefmt=my_datefmt, filename=log_file, filemode="a")
logger = logging.getLogger('__file__')
console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter(my_format, my_datefmt)
console.setFormatter(formatter)
logger.addHandler(console)

# Specify the tokenizer to use for the reward model
TOKENIZER_PATH = "/home/models/Qwen2.5-7B-Instruct"


def clean_text(text):
    import re
    cleaned = re.sub(r'[\(（\[【<][^\)）\]】>]+[\)）\]】>]', '', str(text))
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"^\d+\.\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("*", "")
    return cleaned.strip()


def call_model(gen_model_conf: Dict):
    def func_2(args):
        topic, required_len = args
        prompt = gen_model_conf["prompt_template"](
            content_length=required_len,
            topic=topic
        )
        try:
            model_conf = copy.deepcopy(gen_model_conf)
            del model_conf["prompt_template"]

            result = ""
            for chunk in call_local_llm(prompt, **model_conf):
                result = chunk

            return result.strip()

        except Exception:
            logger.info(traceback.format_exc())
            return "Generation failed (an exception occurred during model invocation)"

    return func_2



def call_model_multi_article(gen_model_conf: Dict, n_samples: int = 8):
    def func_2(args):
        topic, required_len = args
        prompt = gen_model_conf["prompt_template"](
            content_length=required_len,
            topic=topic
        )

        model_conf = copy.deepcopy(gen_model_conf)
        del model_conf["prompt_template"]

        results = []
        try:
            for _ in range(n_samples):
                result = ""
                for chunk in call_local_llm(prompt, **model_conf):
                    result = chunk
                results.append(result.strip())
            return results

        except Exception:
            logger.info(traceback.format_exc())
            return ["Generation failed (an exception occurred during model invocation)"] * n_samples

    return func_2



def generate(input_file: str, gen_model_conf: Dict, output_file: str):
    with open(input_file, "r", encoding="utf-8") as f:
        topics = json.load(f)

    df = pd.DataFrame({
        "topic": [x[0] for x in topics],
        "required_len": [x[1] for x in topics],
    })

    from tqdm.contrib.concurrent import thread_map
    df["response"] = thread_map(
        call_model(gen_model_conf),
        list(zip(df["topic"], df["required_len"])),
        max_workers=64,
        desc="Generating"
    )

    df["cleaned"] = df["response"].apply(clean_text)
    df.to_excel(output_file, index=False, engine="xlsxwriter")


def generate_multi_article(input_file: str, gen_model_conf: Dict, output_file: str):
    with open(input_file, "r", encoding="utf-8") as f:
        topics = json.load(f)

    df = pd.DataFrame({
        "topic": [x[0] for x in topics],
        "required_len": [x[1] for x in topics],
    })

    from tqdm.contrib.concurrent import thread_map

    df["responses"] = thread_map(
        call_model_multi_article(gen_model_conf, n_samples=8),
        list(zip(df["topic"], df["required_len"])),
        max_workers=64,
        desc="Generating"
    )

    for i in range(8):
        df[f"文案{i+1}"] = df["responses"].apply(
            lambda x: clean_text(x[i]) if i < len(x) else ""
        )

    df.drop(columns=["responses"], inplace=True)

    df.to_excel(output_file, index=False, engine="xlsxwriter")


def eval_multi_models():
    eval_topics_file = os.path.join(script_dir, "../program_data/rl/data_rl", "topic_chosen_100_RL_test.json")


    gen_model_conf = {
        "prompt_template": RL_generate_prompt, 
        "temperature": 1,   
        "top_p": 1,         
        "max_tokens": 8192,
        "stream": False,
        "model": "test", 
        "host": "your_host_here",  # replace your host here 
        "port": "your_port_here",  # replace your port here
    }
    
    gen_result_file = os.path.join(script_dir, "../program_data/generate_RL", "generate_results.xlsx")
    generate_multi_article(input_file=eval_topics_file, gen_model_conf=gen_model_conf, output_file=gen_result_file)


if __name__ == "__main__":
    eval_multi_models()
