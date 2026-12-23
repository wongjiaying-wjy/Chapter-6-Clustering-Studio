"""Start this standalone app: python run.py [--port 8502] [--headless]."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description="Start Clustering Studio")
parser.add_argument("--port",type=int,default=8502)
parser.add_argument("--headless",action="store_true")
args = parser.parse_args()
if not importlib.util.find_spec("streamlit"):
    raise SystemExit("Install dependencies first: python -m pip install -r requirements.txt")
command = [sys.executable,"-m","streamlit","run","app.py","--server.port",str(args.port)]
if args.headless:
    command += ["--server.headless","true"]
raise SystemExit(subprocess.call(command,cwd=Path(__file__).resolve().parent))
