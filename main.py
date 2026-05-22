from __future__ import annotations
import subprocess
import sys
from pathlib import Path
def main() -> None:
    app_path = Path(__file__).resolve().parent / "app" / "main.py"
    if not app_path.exists():
        print("Streamlit app entry not found. Expected app/main.py")
        return
    try:
        import streamlit  
    except Exception:
        print("Streamlit is not installed.")
        print("Install dependencies with: pip install -r app/requirements.txt")
        return
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=False)
if __name__ == "__main__":
    main()
