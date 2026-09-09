import httpx
from app.core.config import settings

class NERClient:
    async def extract_entities(self,text):
        url=f"{settings.ner_api_url.rstrip('/')}/api/ner/extrair"
        async with httpx.AsyncClient(timeout=120) as client:
            r=await client.post(url,data={"texto":text,"formato":"json"})
        r.raise_for_status()
        return r.json()
