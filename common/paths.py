"""Project paths. The root is the folder above common/, wherever the code was copied."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_S1 = ROOT / "outputs" / "source_screen"     # every network's checkpoints; HAM10000, DDR and ChestX-ray14 caches and features
OUT_S4 = ROOT / "outputs" / "credibility_checks"     # the ISIC 2018 sets and every later target: caches and features


def code_version():
    """The commit the code comes from, read from CODE_VERSION if present, or else from git."""
    f = ROOT / "CODE_VERSION"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"
