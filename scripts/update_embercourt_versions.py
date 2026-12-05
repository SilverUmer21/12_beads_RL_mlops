"""Refresh the content versions after changing an Embercourt script or stylesheet."""

import re
from hashlib import sha256
from pathlib import Path


def main() -> None:
    static = Path(__file__).resolve().parents[1] / "src/barahai/serve/static"
    entry = static / "index.html"
    html = entry.read_text()
    for name in ("app.js", "embercourt.js", "embercourt.css"):
        version = sha256((static / name).read_bytes()).hexdigest()[:12]
        html, matches = re.subn(r"(/static/" + re.escape(name) + r")\?v=[a-f0-9]+",
                               r"\1?v=" + version, html)
        if matches != 1:
            raise ValueError(f"Expected one versioned reference to {name}, found {matches}")
    entry.write_text(html)


if __name__ == "__main__":
    main()
