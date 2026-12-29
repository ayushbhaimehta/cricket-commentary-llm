"""Turn a "# %%" percent-format script into a notebook (no jupytext needed).

    python scripts/percent_to_ipynb.py notebooks/kaggle/03_vision_shot_eval.py
"""

import json
import re
import sys
from pathlib import Path


def convert(src: Path) -> Path:
    cells = []
    for chunk in re.split(r"(?m)^# %%", src.read_text(encoding="utf-8"))[1:]:
        head, _, body = chunk.partition("\n")
        if head.strip().startswith("[markdown]"):
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.strip("\n").splitlines()]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})
        else:
            code = (f"# {head.strip()}\n" if head.strip() else "") + body.strip("\n")
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code})
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = src.with_suffix(".ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(convert(Path(arg)))
