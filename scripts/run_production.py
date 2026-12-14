"""One-command production start WITHOUT Docker (Windows, macOS, Linux).

    python scripts/run_production.py             # or on Windows: scripts\\start_production.bat

What it does, in order:
  1. Loads settings from .env (creates it from .env.example on the first run).
     Variables already set in the terminal win over .env.
  2. Checks Python version, that the project is installed, and that the port is free.
  3. Trains the model if artifacts/ has none yet.
  4. Checks Ollama is running and the model is pulled (warns and falls back to
     template summaries if not; --require-llm makes that an error instead).
  5. Starts the production server (scripts/serve.py): several workers, no reload.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def say(status: str, message: str) -> None:
    print(f"[{status:<4}] {message}", flush=True)


def load_env_file(path: Path) -> int:
    """Minimal .env reader: KEY=VALUE lines, # comments, optional quotes.
    Does not override variables already set in the environment."""
    count = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            count += 1
    return count


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    parser.add_argument("--require-llm", action="store_true", help="refuse to start without Ollama")
    args = parser.parse_args()
    os.chdir(ROOT)
    print("PharmaSentinel production launcher (no Docker)\n", flush=True)

    # 1. Settings ----------------------------------------------------------------
    env_path = Path(args.env_file)
    if not env_path.exists() and (ROOT / ".env.example").exists():
        shutil.copy(ROOT / ".env.example", env_path)
        say("NEW", f"created {env_path.name} from .env.example (edit it to change settings)")
    if env_path.exists():
        say("OK", f"loaded {load_env_file(env_path)} setting(s) from {env_path.name}")
    else:
        say("WARN", "no .env file; using defaults")

    # 2. Environment --------------------------------------------------------------
    if sys.version_info < (3, 10):
        say("FAIL", f"Python 3.10+ needed, found {sys.version.split()[0]}")
        return 1
    say("OK", f"Python {sys.version.split()[0]} at {sys.executable}")
    try:
        # Imported only now: settings read the environment variables loaded above.
        from pvsentinel.config import settings
        from pvsentinel.models.summarizer import OllamaSummarizer
    except ImportError:
        say("FAIL", 'project not installed in this Python. Activate .venv, then: pip install -e .')
        return 1

    port = int(os.getenv("PORT") or os.getenv("API_PORT") or "8000")
    if port_in_use(port):
        say("FAIL", f"port {port} is already in use (another server running?). Stop it, or set PORT in .env")
        return 1
    say("OK", f"port {port} is free")

    # 3. Model --------------------------------------------------------------------
    if settings.paths.classifier.exists():
        say("OK", f"model found: {settings.paths.classifier.relative_to(ROOT)}")
    else:
        say("WAIT", "no trained model yet; training on synthetic data (takes a few seconds)...")
        result = subprocess.run([sys.executable, "scripts/train.py", "--data", "synthetic"],
                                capture_output=True, text=True)
        if result.returncode != 0 or not settings.paths.classifier.exists():
            print(result.stdout[-2000:], result.stderr[-2000:], sep="\n")
            say("FAIL", "training failed (output above)")
            return 1
        say("OK", "model trained and saved")

    # 4. LLM ----------------------------------------------------------------------
    provider = settings.llm.provider
    if provider in ("ollama", "auto"):
        if OllamaSummarizer(settings.llm).is_ready():
            say("OK", f"Ollama ready at {settings.llm.ollama_url} with {settings.llm.ollama_model}")
        else:
            fix = f"start the Ollama app, then: ollama pull {settings.llm.ollama_model}"
            if args.require_llm:
                say("FAIL", f"Ollama not ready ({fix})")
                return 1
            say("WARN", f"Ollama not ready; summaries will use the template ({fix})")
    else:
        say("OK", f"LLM provider: {provider}")

    if settings.api.api_key:
        say("OK", "API key required (callers send header X-API-Key)")
    else:
        say("WARN", "PVS_API_KEY is empty: the API is open to anyone who can reach this machine")

    # 5. Serve --------------------------------------------------------------------
    print(f"\nDocs: http://localhost:{port}/docs    Stop: Ctrl+C\n", flush=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    import serve  # noqa: E402  (scripts/serve.py)

    serve.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
