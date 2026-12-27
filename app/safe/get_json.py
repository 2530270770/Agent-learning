import requests


def safe_get_json(url: str, params: dict) -> dict:
    """安全地请求 API，避免网络异常直接中断 Agent。"""

    try:
        response = requests.get(
            url,
            params=params,
            timeout=(5, 20),
        )

        response.raise_for_status()

        return response.json()

    except requests.Timeout:
        raise RuntimeError("天气 API 请求超时，请稍后重试")

    except requests.RequestException as e:
        raise RuntimeError(f"天气 API 请求失败：{e}")

    except ValueError:
        raise RuntimeError("天气 API 返回了无效 JSON")