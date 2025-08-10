import asyncio
from typing import Annotated
import os
from dotenv import load_dotenv# type: ignore
from fastmcp import FastMCP# type: ignore
from fastmcp.server.auth.providers.bearer import BearerAuthProvider, RSAKeyPair # type: ignore
from mcp import ErrorData, McpError
from mcp.server.auth.provider import AccessToken
from mcp.types import INVALID_PARAMS
from pydantic import Field
import yt_dlp
import requests
from transformers import pipeline

# --- Load environment variables ---
load_dotenv()

TOKEN = os.environ.get("AUTH_TOKEN")
MY_NUMBER = os.environ.get("MY_NUMBER")

assert TOKEN is not None, "Please set AUTH_TOKEN in your .env file"
assert MY_NUMBER is not None, "Please set MY_NUMBER in your .env file"

# --- Auth Provider ---
class SimpleBearerAuthProvider(BearerAuthProvider):
    def __init__(self, token: str):
        k = RSAKeyPair.generate()
        super().__init__(public_key=k.public_key, jwks_uri=None, issuer=None, audience=None)
        self.token = token

    async def load_access_token(self, token: str) -> AccessToken | None:
        if token == self.token:
            return AccessToken(
                token=token,
                client_id="puch-client",
                scopes=["*"],
                expires_at=None,
            )
        return None

# --- YouTube Transcript & Summary ---
def get_transcript_from_youtube(url: str) -> str:
    """Download transcript from a YouTube video."""
    ydl_opts = {
        "skip_download": True,
        "writesubtitles": True,
        "subtitleslangs": ["en"],
        "writeautomaticsub": True
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        subtitles = info.get("requested_subtitles", {})
        if "en" not in subtitles:
            raise McpError(ErrorData(code=INVALID_PARAMS, message="No English subtitles found."))
        subtitles_url = subtitles["en"]["url"]
        transcript_text = requests.get(subtitles_url).text
        return transcript_text

def summarize_text(text: str, max_len: int = 200) -> str:
    """Summarize a given text using a local transformer model."""
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    summary = summarizer(text, max_length=max_len, min_length=50, do_sample=False)
    return summary[0]["summary_text"]

# --- MCP Server Setup ---
mcp = FastMCP(
    "YouTube Summarizer MCP Server",
    auth=SimpleBearerAuthProvider(TOKEN),
)

# --- Tool: validate (required by Puch) ---
@mcp.tool
async def validate() -> str:
    return MY_NUMBER

# --- Tool: Summarize YouTube ---
@mcp.tool(description="Summarize a YouTube video from a provided link.")
async def summarize_youtube(
    url: Annotated[str, Field(description="YouTube video URL to summarize")]
) -> str:
    try:
        transcript = get_transcript_from_youtube(url)
        return summarize_text(transcript)
    except Exception as e:
        raise McpError(ErrorData(code=INVALID_PARAMS, message=str(e)))

# --- Run MCP Server ---
async def main():
    print("🚀 Starting YouTube Summarizer MCP server on http://0.0.0.0:8086")
    await mcp.run_async("streamable-http", host="0.0.0.0", port=8086)

if __name__ == "__main__":
    asyncio.run(main())
