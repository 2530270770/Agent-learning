import requests

url = "https://api.llm.ustc.edu.cn/v1/chat/completions"

headers = {
    "Authorization": "Bearer sk-mymo-q0G4dDOD9z9_CBgbYUzWkRCR7bBwVrhpJKCIcE",
    "Content-Type": "application/json"
}

data = {
    "model": "deepseek-flash",
    "messages": [
        {
            "role": "user",
            "content": "什么是 RAG？"
        }
    ],
    "stream": False
}

response = requests.post(
    url=url,
    headers=headers,
    json=data,
    timeout=60
)

print("状态码:", response.status_code)
print("响应内容:", response.json())