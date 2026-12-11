"""Bulk-download the BMT dataset (Synapse syn55262661) locally.

Requires a Synapse personal access token (registration-gated dataset):
save it in 'Synapse token.md' next to the script, or point the
SYNAPSE_TOKEN_FILE environment variable at it. Files: 600 JPGs named
'<CLASS> (<n>).JPG' with CLASS in {HSIL, LSIL, NIL}. Downloads
sequentially into data_raw/bmt/<CLASS>/.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

_tok_path = os.environ.get("SYNAPSE_TOKEN_FILE", "Synapse token.md")
if not os.path.exists(_tok_path):
    sys.exit(
        "BMT (Synapse syn55262661) is registration-gated: create a Synapse "
        "personal access token, save it in 'Synapse token.md' (or set "
        "SYNAPSE_TOKEN_FILE), then rerun."
    )
TOK = open(_tok_path).read().strip()
FILES = json.load(open("/tmp/bmt_files.json"))
OUT = "data_raw/bmt"

CLASS_MAP = {"HSIL": "HSIL", "LSIL": "LSIL", "NIL": "NILM"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def fetch(fid, name, dst):
    url = f"https://repo-prod.prod.sagebase.org/repo/v1/entity/{fid}/file"
    req = urllib.request.Request(
        url, headers={"Authorization": "Bearer " + TOK, "User-Agent": "Mozilla/5.0"}
    )
    op = urllib.request.build_opener(NoRedirect)
    try:
        r = op.open(req, timeout=120)
        loc = r.url
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 307, 303):
            raise
        loc = e.headers["Location"]
    req2 = urllib.request.Request(loc, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req2, timeout=120) as r2:
        data = r2.read()
    if data[:2] not in (b"\xff\xd8", b"II") and b"<Error>" in data[:2000]:
        raise RuntimeError("S3 error for " + name)
    open(dst, "wb").write(data)
    return len(data)


def _one(fid, name):
    cls = CLASS_MAP[name.split(" ")[0]]
    d = os.path.join(OUT, cls)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, name.replace(" ", "_"))
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        return ("skip", name)
    for attempt in range(4):
        try:
            n = fetch(fid, name, dst)
            return ("ok", name)
        except Exception as e:
            time.sleep(1.5 + attempt * 2)
            last = repr(e)[:120]
    return ("fail", name + " " + last)


def main():
    os.makedirs(OUT, exist_ok=True)
    log = open("data_raw/bmt_download.log", "a")
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_one, fid, name) for fid, name in FILES]
        for fu in as_completed(futs):
            st, name = fu.result()
            log.write(f"{st} {name}\n")
            log.flush()
            done += st in ("ok", "skip")
    # legacy loop comment: previous sequential loop removed
    log.write(f"DONE {done}/{len(FILES)}\n")
    log.close()
    print("done", done, "/", len(FILES))


if __name__ == "__main__":
    main()
