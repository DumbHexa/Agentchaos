import requests


async def fetch_status(url):
    return requests.get(url)
