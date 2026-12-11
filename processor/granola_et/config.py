from __future__ import annotations

import os
import shutil
from pathlib import Path

HOME = Path(os.environ.get("GRANOLA_ET_HOME", Path.home() / "Library/Application Support/granola-et"))
QUEUE = HOME / "queue"
LOGS = HOME / "logs"
MODELS = HOME / "models"
ET_MODEL = MODELS / "ggml-et-turbo-2604.bin"  # TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604
LID_MODEL = MODELS / "ggml-large-v3-turbo.bin"  # multilingual, used only to identify the language
VAD_MODEL = MODELS / "ggml-silero-v5.1.2.bin"
WHISPER = shutil.which("whisper-cli") or "/opt/homebrew/bin/whisper-cli"

GRANOLA_MCP = "https://mcp.granola.ai/mcp"
SOURCE_APP = "estonian-whisper"  # must not contain "granola": Granola treats that as an account migration and refuses
KEYCHAIN_SERVICE = "granola-et-mcp"
JOB_TTL_DAYS = 7
