# -*- coding:utf-8 -*-
import os
import sys
script_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(script_dir)


import json
import requests
import emoji
import re
import traceback
from openai import OpenAI
import jsonlines
from typing import Iterator, List
from collections import OrderedDict
import pandas as pd

def req_qwen3(prompt, temperature=0.6, top_p=0.95, max_tokens=10000, enable_thinking=True, host="your_host_here", port=8001): # you need to change your host here
    url = f"http://{host}:{port}/v1/chat/completions"

    payload_dict = {
        "model": "Qwen3-32B",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "top_k": 20,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if not enable_thinking:
        payload_dict.update({"chat_template_kwargs": {"enable_thinking": False}})
    payload = json.dumps(payload_dict)
    headers = {
        'Content-Type': 'application/json'
    }

    try:
        response = requests.request("POST", url, headers=headers, data=payload)
        json_resp = response.json()
        reasoning_content = json_resp["choices"][0]["message"]["reasoning_content"]
        content = json_resp['choices'][0]['message']['content']
        if enable_thinking:
            return reasoning_content, content
        else:
            return None, reasoning_content
    except BaseException as e:
        raise e
    

def remove_emoji(text: str) -> str:
    text = emoji.replace_emoji(text, replace='')
    special_symbols = re.compile(
        "[\u00A9\u00AE\u2122\u2139"  # ©, ®, ™, ℹ️
        "\u2190-\u21FF"  # ← → ↖ ↘
        "\u2300-\u23FF"  # ⌚ ⏳ ⏏
        "\u2460-\u24FF"  #  ⓿ ➊ ➋
        "\u25A0-\u25FF"  #  ■ ▲ ▶
        "\u2600-\u26FF"  #  ☀ ☎ ☠ ⚠
        "\u2700-\u27BF"  #  ✂ ✉ ✔
        "\u2B00-\u2BFF"  #  ⬛ ⭐
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols & Pictographs
        "\U0001FA70-\U0001FAFF"  # Symbols & Pictographs Extended-A
        "]", flags=re.UNICODE
    )
    
    return special_symbols.sub('', text)


def request_web_search(query, backend='google', get_text=True, timelimit='m'):
    request_data = {
        'query': query,
        'timelimit': timelimit,
        'get_text': get_text,
        'backend': backend
    }
    try:
        resp = requests.post('your_url_here', json=request_data, timeout=30) # you need to change your url here
    except:
        return []
    if resp.status_code != 200:
        return []
    resp_json = resp.json()
    if resp_json['code'] != 200:
        print(resp_json['mes'])
        return []
    results = resp_json['results']
    return results


def call_ali_model(prompt: str, model_name: str, temperature: float=0.6, top_p: float=0.95, max_tokens=8192, stream: bool=False) -> Iterator:
    url = "your_api_url_here" # change your api url here
    api_key = "your_api_key_here" # change your api url here

    client = OpenAI(
        api_key=api_key,
        base_url=url,
    )

    try:
        chat_response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream,
        )

        if not stream:
            reasoning_content = chat_response.choices[0].message.model_extra.get("reasoning_content", None)
            yield reasoning_content, chat_response.choices[0].message.content
        else:
            whether_reasoning = False
            for chunk in chat_response:
                reasoning_content = chunk.choices[0].delta.model_extra.get("reasoning_content", None)
                content = chunk.choices[0].delta.content
                if reasoning_content:
                    whether_reasoning = True
                    yield reasoning_content
                if content:
                    if whether_reasoning:
                        whether_reasoning = False
                        yield f"</think>\n\n{content}"
                    else:
                        yield content
    except BaseException as e:
        raise e
    
   
def call_local_llm(prompt, temperature=0.7, top_p=0.8, max_tokens=8192, stream=False, model="ReasonRM", host="your_host_here", port=8002): # replace your host here
    openai_api_key = "your_api_key_here"  # replace your api key here
    openai_api_base = f"http://{host}:{port}/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    try:
        chat_response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            extra_body={
                "repetition_penalty": 1.05,
                "top_k": 20,
            },
            stream=stream,
        )

        if not stream:
            yield chat_response.choices[0].message.content
        else:
            for chunk in chat_response:
                content = chunk.choices[0].delta.content
                if content:
                    yield content
    except BaseException as e:
        raise e



if __name__ == "__main__":
    
    # reasoning_content, content = req_qwen3("hello")
    # print(reasoning_content)
    # print(content)
    
    
    # for result in call_ali_model("hello", model_name="qwen3-235b-a22b-thinking-2507"):
    #     reasoning_content, content = result
    # print(reasoning_content)
    # print(content)

    # for result in call_ali_model("hello", model_name="qwen3-235b-a22b-instruct-2507"):
    #     reasoning_content, content4 = result
    # print(content4)


    related_articles = request_web_search("Is having a million yuan in savings considered wealthy in Shanghai?")
    if len(related_articles) == 0:
        related_article = "[]"
    else:
        text = related_articles[0].get("main_text", "")
        related_article = text[:5000]

    print("related_article:",related_article)



    
    

    


    
    
    
    