import asyncio


async def fetch_status(client, url):
    async with asyncio.timeout(2):
        return await client.get(url)
