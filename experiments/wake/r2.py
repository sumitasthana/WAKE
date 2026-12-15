"""Persistence on Cloudflare R2.

Colab and RunPod machines are temporary. Anything written only to their local
disk is gone when the session ends. So the embedding cache and every run
folder are copied to an R2 bucket, which is S3 compatible, and copied back at
the start of the next session.

Everything this project writes lives under one sub-folder inside the bucket:

    wake/cache/...      encoder features, the slow part of Gate 1
    wake/runs/...       one folder per run, plus index.csv

Credentials come from four environment variables, which you can keep in a
`.env` file in the project root (it is gitignored, never commit it):

    R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET

If they are not set, every function here does nothing and says so. That is on
purpose: Gate 0 runs offline on a laptop and must not need a bucket.
"""

import os

PREFIX = "wake"  # the project sub-folder inside the bucket

_VARS = ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")


def load_env(path=None):
    """Read KEY=value lines from a .env file into the environment.

    Lines that are blank or start with # are skipped. Values already in the
    environment win, so a Colab secret is not overwritten by a stale file.

    With no path given it looks in the experiments folder and then in the
    repository root above it, which is where .env actually lives.
    """
    if path is None:
        from wake.common import root

        here = root()
        for candidate in (os.path.join(here, ".env"),
                          os.path.join(os.path.dirname(here), ".env")):
            if os.path.exists(candidate):
                path = candidate
                break
    if not path or not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key not in os.environ:
                os.environ[key] = value.strip().strip('"').strip("'")
    return True


def configured():
    """True when all four variables are set."""
    return all(os.environ.get(v) for v in _VARS)


def _client():
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def _files(local_dir):
    for folder, _, names in os.walk(local_dir):
        for name in names:
            full = os.path.join(folder, name)
            rel = os.path.relpath(full, local_dir).replace(os.sep, "/")
            yield full, rel


def push(local_dir, key_prefix, quiet=False):
    """Copy a local folder up to wake/<key_prefix>/. Returns the file count."""
    if not configured() or not os.path.isdir(local_dir):
        return 0
    s3, bucket, n = _client(), os.environ["R2_BUCKET"], 0
    for full, rel in _files(local_dir):
        s3.upload_file(full, bucket, f"{PREFIX}/{key_prefix}/{rel}")
        n += 1
    if n and not quiet:
        print(f"  r2: pushed {n} file(s) to {PREFIX}/{key_prefix}/")
    return n


def pull(key_prefix, local_dir, quiet=False):
    """Copy wake/<key_prefix>/ down into a local folder. Returns the count.

    Files that already exist locally with the same size are skipped, so
    re-running a notebook cell does not re-download the feature cache.
    """
    if not configured():
        return 0
    s3, bucket, n = _client(), os.environ["R2_BUCKET"], 0
    os.makedirs(local_dir, exist_ok=True)
    pages = s3.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=f"{PREFIX}/{key_prefix}/"
    )
    for page in pages:
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(f"{PREFIX}/{key_prefix}/"):]
            if not rel:
                continue
            dest = os.path.join(local_dir, *rel.split("/"))
            if os.path.exists(dest) and os.path.getsize(dest) == obj["Size"]:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            s3.download_file(bucket, obj["Key"], dest)
            n += 1
    if n and not quiet:
        print(f"  r2: pulled {n} file(s) from {PREFIX}/{key_prefix}/")
    return n


def push_file(local_path, key):
    """Copy one local file up to wake/<key>. True when it happened."""
    if not configured() or not os.path.exists(local_path):
        return False
    _client().upload_file(local_path, os.environ["R2_BUCKET"], f"{PREFIX}/{key}")
    return True


def pull_file(key, local_path):
    """Copy wake/<key> down to a local path. True when it happened.

    A missing object is not an error: it just means nothing was cached yet.
    """
    if not configured():
        return False
    try:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        _client().download_file(os.environ["R2_BUCKET"], f"{PREFIX}/{key}", local_path)
        return True
    except Exception:
        return False


def push_cache(quiet=False):
    from wake.common import cache_dir

    return push(cache_dir(), "cache", quiet)


def pull_cache(quiet=False):
    from wake.common import cache_dir

    return pull("cache", cache_dir(), quiet)


def status():
    """One line saying whether R2 is on, without showing any secret."""
    if not configured():
        missing = [v for v in _VARS if not os.environ.get(v)]
        return f"R2 off, missing: {', '.join(missing)}"
    return f"R2 on, bucket {os.environ['R2_BUCKET']}, prefix {PREFIX}/"
