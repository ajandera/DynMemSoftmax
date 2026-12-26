"""Fetch the original records from the two data custodians before submitting jobs."""
from pathlib import Path
import urllib.request
import hashlib
import time

sources = {f"cwru/{i}.mat": f"https://engineering.case.edu/sites/default/files/{i}.mat" for i in range(105,109)}
for i in (100,101,103,105,106,115,119,200,203,215):
    for suffix in ("hea","dat","atr"):
        sources[f"mitdb/{i}.{suffix}"] = f"https://physionet.org/files/mitdb/1.0.0/{i}.{suffix}"
for filename, url in sources.items():
    path = Path(filename)
    path.parent.mkdir(exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    if data.lstrip().startswith(b"<"):
        raise ValueError(f"Unexpected HTML for {filename}")
    path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), filename, sep="  ")
