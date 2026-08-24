import os
import traceback
import aiohttp
from openai import OpenAI

async def call_openai_model_async(prompt, model_name, timeout_s: int = 1200):
    url = "your_api_url_here" # change your api url here
    model = model_name
    headers = {
        'Content-Type': 'application/json',
        'Authorization': "your_api_key_here", # change your api key here
    }
    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": False,
    }

    client_timeout = aiohttp.ClientTimeout(
        total=timeout_s,
        connect=min(30, timeout_s),
        sock_connect=min(30, timeout_s),
        sock_read=timeout_s,
    )

    json_resp = None  
    try:
        import os
        os.environ["ALL_PROXY"] = "http://your_proxy_here:port"  # change your proxy here
        proxy = os.environ.get("ALL_PROXY", None)
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(url, headers=headers, json=data, proxy=proxy) as response:
                json_resp = await response.json()
                content = json_resp.get("choices", [{}])[0].get("message", {}).get("content")
                token_usage = json_resp.get("usage")
                if json_resp.get("choices", [{}])[0].get("message", {}).get("reasoning_content"):
                    reasoning_content = json_resp["choices"][0]["message"]["reasoning_content"]
                    return reasoning_content, content, token_usage
                else:
                    return None, content, token_usage
    except Exception as e:
        print(e)
        print(traceback.format_exc())
        return None, None, None


async def call_openai_model_with_reasoning(prompt: str, model_name: str, timeout_s: int = 1200):
    client = OpenAI(api_key="your_api_key_here") # change your api key here
    
    params = {
        "model": model_name,
        "input": prompt,
        "reasoning": {
            "effort": "medium",         
            "summary": "auto"           
        }
    }
    
    try:
        response = await asyncio.get_event_loop().run_in_executor(None, lambda: client.responses.create(**params))
        data = response.model_dump()
        
        reasoning_item = next((o for o in data["output"] if o["type"] == "reasoning"), None)
        message_item = next((o for o in data["output"] if o["type"] == "message"), None)
        
        reasoning_summary = reasoning_item.get("summary") if reasoning_item else None
        content = message_item["content"][0]["text"] if message_item else None
        
        return reasoning_summary, content, data.get("metadata")
    except Exception as e:
        print("Error:", e)
        return None, None, None
   


async def call_deepseek_doubao_async(prompt, model_name, timeout_s: int = 1200):
    url = "your_api_url_here" # change your api url here
    api_key = "your_api_key_here" # change your api key here

    if model_name == "deepseek-reasoner":
        model = "ep-20250313174309-klhfv"
    elif model_name == "deepseek-chat":
        model = "ep-20250313174611-lg6k6"
    elif model_name == "DeepSeek-V3.1":
        model = "deepseek-v3-1-250821"
    elif model_name == "doubao_seed_1.6_thinking":
        model = "doubao-seed-1-6-thinking-250715"
    else:
        model = model_name

    headers = {
        'Content-Type': 'application/json',
        'Authorization': api_key,
    }
    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": False,
        "max_tokens": 8192,
        "thinking": {
            "type": "enabled"
        }
    }

    client_timeout = aiohttp.ClientTimeout(
        total=timeout_s,
        connect=min(30, timeout_s),
        sock_connect=min(30, timeout_s),
        sock_read=timeout_s,
    )

    json_resp = None
    try:
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(url, headers=headers, json=data) as response:
                json_resp = await response.json()
                # logger.info(json_resp)
                content = json_resp.get("choices", [{}])[0].get("message", {}).get("content")
                token_usage = json_resp.get("usage")
                if json_resp.get("choices", [{}])[0].get("message", {}).get("reasoning_content"):
                    reasoning_content = json_resp["choices"][0]["message"]["reasoning_content"]
                    return reasoning_content, content, token_usage
                else:
                    return None, content, token_usage
    except Exception:
        return None, None, None




if __name__ == "__main__":
    import asyncio    
    
    print(asyncio.run(call_openai_model_async("hello", "gpt-5-mini")))
    _, content1, token_usage=asyncio.run(call_deepseek_doubao_async("hello", "DeepSeek-V3.1"))
    print(content1)
    _, content2, token_usage=asyncio.run(call_deepseek_doubao_async("hello", "doubao_seed_1.6_thinking"))
    print(content2)
    