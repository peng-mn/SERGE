# -*- coding: utf-8 -*-
import time
import grpc
import json
import chat_llm_pb2_grpc
import chat_llm_pb2
import signal
import requests


class TimeoutException(Exception):
    """ Simple Exception to be called on timeouts. """
    pass


def _timeout(signum, frame):
    """ Raise an TimeoutException.

    This is intended for use as a signal handler.
    The signum and frame arguments passed to this are ignored.

    """
    raise TimeoutException()

import concurrent.futures

def get_llm_wrapper(
    content,
    grpc_server: str = 'localhost:50053',
    server_name="openai",
    model="gpt-4",
    temperature=0.7,
    max_tokens=1000,
    top_p=0.9,
    frequency_penalty=0.1,
    presence_penalty=0.1,
    timeout: int = 300,   
):

    def _call_llm():
        result = get_llm(content, grpc_server, server_name, model,
                         temperature, max_tokens, top_p,
                         frequency_penalty, presence_penalty)
        return result.strip("\"")

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_call_llm)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"LLM call timed out (exceeded {timeout} seconds)")
        except Exception as e:
            raise RuntimeError(f"LLM call failed: {e}")


def get_llm(content, grpc_server: str = 'localhost:50053', server_name="openai", model="gpt-4", temperature=0.7, max_tokens=1000, top_p=0.9, frequency_penalty=0.1, presence_penalty=0.1):
    with grpc.insecure_channel(grpc_server) as channel:
        stub = chat_llm_pb2_grpc.ChatLLMBotStub(channel)
        request = chat_llm_pb2.ChatLLMRequest(
            module_name='Test_summary',
            timestamp=int(time.time()),
            userid=1,
            cid=1,
            rid=1,
            server_name=server_name,
            content=content,
            stream=False,
            model_param=json.dumps(
                {"model": model, "frequency_penalty": frequency_penalty, "presence_penalty": presence_penalty, "temperature": temperature, "top_p": top_p, 'max_tokens': max_tokens})
        )

        response = stub.ChatLLM(request)
        if response.error_code != 0:
            raise Exception(f"Error: {response.error_code}")
        else:
            return response.reply_content.encode('utf-8').decode('unicode_escape')
        


def get_llm_stream(content, grpc_server: str = 'localhost:50053', server_name="openai", model="gpt-4"):
    with grpc.insecure_channel(grpc_server) as channel:
        stub = chat_llm_pb2_grpc.ChatLLMBotStub(channel)
        request = chat_llm_pb2.ChatLLMRequest(
            module_name='Test_summary',
            timestamp=int(time.time()),
            userid=1,
            cid=1,
            rid=1,
            server_name=server_name,
            content=content,
            stream=True,
            model_param=json.dumps(
                {"model": model, "frequency_penalty": 0.1, "presence_penalty": 0.1, "temperature": 0.7, "top_p": 0.9})
        )

        response = stub.ChatLLMStream(request)
        for resp in response:
            print(json.loads(resp.reply_content)['content'], end="")
        return response




if __name__ == '__main__':
    grpc_server = "your_api_url_here"        # # you need to change your api url here
    server_name2model = {
        "openai": "gpt-4o",                      
        "moonshot": "kimi-k2-0905-preview",          
        "deepseek":"deepseek-ai/DeepSeek-V3.1", 
        "idea": "Qwen2-72B-Instruct", 
        "pplx": "sonar-medium-chat",            
        "deepseek": "deepseek-chat",            
        "doubao":"doubao_seed_1.6_thinking",    
        "doubao": "doubao_pro_32k",             
        "idea": "Qwen2-7B-Instruct",
        
    }

    try:
        
        result = get_llm_wrapper("hello", "your_api_url_here", "moonshot", "kimi-k2-0905-preview")
        print(result)
    except:
        import traceback
        print(traceback.format_exc())
