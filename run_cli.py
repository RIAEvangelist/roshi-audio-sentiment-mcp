"""Direct CLI entrypoint for Roshi's Audio Sentiment MCP."""
import sys
from audio_sentiment_mcp.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
