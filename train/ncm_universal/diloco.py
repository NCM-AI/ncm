"""DiLoCo sync helpers (HF transport) para exp22_train_diloco.py.

- list_files: lista basenames de arquivos em diloco/<run> via HF tree API
- upload: HfApi.upload_file com retry
- download: Range paralelo (pure requests) direto para arquivo local
- save_state_fp16 / load_state: pesos do modelo (tx+textcond) em fp16 (half I/O)
- average_files: media fp32 dos estados (arquivos fp16) -> salva fp16
"""
import concurrent.futures as cf
import os
import re
import threading
import time

import requests


def _session():
    th = threading.local()
    if not hasattr(th, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": "ncm-diloco/1.0"})
        th.s = s
    return th.s


def list_files(repo, prefix, tok, timeout=30):
    """Set de basenames presentes em `prefix` no repo HF (dataset)."""
    s = _session()
    headers = {"Authorization": "Bearer " + tok} if tok else {}
    url = "https://huggingface.co/api/datasets/%s/tree/main/%s?recursive=true&limit=1000" % (
        repo, prefix.strip("/"))
    out = set()
    while url:
        r = s.get(url, headers=headers, timeout=timeout)
        if r.status_code == 404:
            break
        r.raise_for_status()
        for it in r.json():
            if it.get("type") == "file":
                out.add(it["path"].split("/")[-1])
        link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def upload(api, repo, src, path_in_repo, log=print, tries=5):
    last = None
    for i in range(tries):
        try:
            api.upload_file(path_or_fileobj=src, path_in_repo=path_in_repo,
                            repo_id=repo, repo_type="dataset")
            return True
        except Exception as e:
            last = e
            try:
                log("DILOCO_UPLOAD_ERR %s try %d: %s" % (path_in_repo, i + 1, str(e)[:160]))
            except Exception:
                pass
            time.sleep(8 * (i + 1))
    raise RuntimeError("upload failed %s: %s" % (path_in_repo, str(last)[:200]))


def pwrite_all(fd, data, pos):
    view = memoryview(data)
    if hasattr(os, "pwrite"):
        done = 0
        while done < len(view):
            n = os.pwrite(fd, view[done:], pos + done)
            if n <= 0:
                raise IOError("pwrite failed")
            done += n
    else:
        os.lseek(fd, pos, os.SEEK_SET)
        os.write(fd, view)


def download(repo, path_in_repo, dest, tok, conns=8, chunk_mb=8, log=print):
    url = "https://huggingface.co/datasets/%s/resolve/main/%s" % (repo, path_in_repo)
    h = {"Authorization": "Bearer " + tok} if tok else {}
    r = requests.get(url, headers={**h, "Range": "bytes=0-0"}, timeout=120,
                     stream=True, allow_redirects=True)
    if r.status_code not in (200, 206):
        raise RuntimeError("download %s HTTP %s %s" % (path_in_repo, r.status_code, r.text[:100]))
    final_url = r.url
    cr = r.headers.get("Content-Range", "")
    total = int(cr.rsplit("/", 1)[1]) if "/" in cr else int(r.headers.get("Content-Length") or 0)
    r.close()
    if total <= 0:
        raise RuntimeError("download %s no size" % path_in_repo)
    chunk = max(1, chunk_mb) * 1024 * 1024
    tasks = []
    pos = 0
    while pos < total:
        end = min(total, pos + chunk)
        tasks.append((pos, end))
        pos = end
    tmp = dest + ".tmp"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)

    def fetch(task):
        start, end = task
        want = end - start
        last = None
        for attempt in range(5):
            try:
                rr = _session().get(final_url, headers={"Range": "bytes=%d-%d" % (start, end - 1)},
                                    timeout=180, stream=True)
                if rr.status_code not in (200, 206):
                    raise RuntimeError("HTTP %s" % rr.status_code)
                got = 0
                buf = bytearray()
                for ch in rr.iter_content(1024 * 1024):
                    if not ch:
                        continue
                    buf.extend(ch)
                    if len(buf) >= 4 * 1024 * 1024:
                        pwrite_all(fd, bytes(buf), start + got)
                        got += len(buf)
                        buf.clear()
                if buf:
                    pwrite_all(fd, bytes(buf), start + got)
                    got += len(buf)
                rr.close()
                if got != want:
                    raise RuntimeError("short %d/%d" % (got, want))
                return want
            except Exception as e:
                last = e
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError("chunk failed: %s" % last)

    try:
        with cf.ThreadPoolExecutor(max_workers=max(1, conns)) as ex:
            for _ in ex.map(fetch, tasks):
                pass
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, dest)
    return total


def save_state_fp16(path, net, tc, rnd, rank, dtype="fp16"):
    import torch
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    obj = {
        "tx": {k: v.detach().to(dt).cpu().contiguous() for k, v in net.state_dict().items()},
        "textcond": {k: v.detach().to(dt).cpu().contiguous() for k, v in tc.state_dict().items()},
        "round": rnd, "rank": rank,
    }
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_state(net, tc, path):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(d["tx"])
    tc.load_state_dict(d["textcond"])
    return d


def average_files(own_path, peer_paths, out_path, nranks, dtype="fp16"):
    import torch
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    acc = torch.load(own_path, map_location="cpu", weights_only=False)
    for part in ("tx", "textcond"):
        for k in list(acc[part].keys()):
            acc[part][k] = acc[part][k].float()
    for p in peer_paths:
        d = torch.load(p, map_location="cpu", weights_only=False)
        for part in ("tx", "textcond"):
            for k, v in d[part].items():
                acc[part][k].add_(v.float())
        del d
    for part in ("tx", "textcond"):
        for k in list(acc[part].keys()):
            acc[part][k] = (acc[part][k] / float(nranks)).to(dt).contiguous()
    tmp = out_path + ".tmp"
    torch.save({"tx": acc["tx"], "textcond": acc["textcond"]}, tmp)
    os.replace(tmp, out_path)
    return acc
