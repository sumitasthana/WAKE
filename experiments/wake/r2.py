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

import hashlib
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


_loaded = False


def configured():
    """True when all four variables are set.

    Reads .env the first time it is asked, so a plain `python gate0.py` picks
    up the credentials without the script having to know about them.
    """
    global _loaded
    if not _loaded:
        _loaded = True
        load_env()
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


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_back(s3, bucket, key):
    """Stream an object down and return its digest and size, without saving it."""
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    digest, size = hashlib.sha256(), 0
    try:
        for chunk in iter(lambda: body.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    finally:
        body.close()
    return digest.hexdigest(), size


def _upload(s3, bucket, local_path, key):
    """Upload one file and read it back to prove it arrived whole.

    A half-written results file is worse than no file, because you find out
    months later when the number in the paper cannot be traced. The hash is
    stored with the object so a later download can check itself too.

    botocore retries sending a request, but not a response body that dies part
    way through, so the read back is retried here. Reading changes nothing, so
    repeating it is always safe.
    """
    digest = _sha256(local_path)
    size = os.path.getsize(local_path)
    s3.upload_file(local_path, bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
    for attempt in range(3):
        try:
            got_digest, got_size = _read_back(s3, bucket, key)
            break
        except Exception:
            if attempt == 2:
                raise
    if got_size != size or got_digest != digest:
        raise ValueError(f"r2 upload did not arrive whole: {key}")
    return digest


def _download(s3, bucket, key, dest):
    """Download to a temporary name, check the hash, then move it into place.

    Checking only happens when the object carries a sha256, which everything
    written by _upload does. Writing to a temporary name first means an
    interrupted download never looks like a finished file.
    """
    want = s3.head_object(Bucket=bucket, Key=key).get("Metadata", {}).get("sha256")
    tmp = dest + ".part"
    try:
        s3.download_file(bucket, key, tmp)
        if want and _sha256(tmp) != want:
            raise ValueError(f"r2 download did not arrive whole: {key}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def push(local_dir, key_prefix, quiet=False):
    """Copy a local folder up to wake/<key_prefix>/. Returns the file count."""
    if not configured() or not os.path.isdir(local_dir):
        return 0
    s3, bucket, n = _client(), os.environ["R2_BUCKET"], 0
    for full, rel in _files(local_dir):
        _upload(s3, bucket, full, f"{PREFIX}/{key_prefix}/{rel}")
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
            _download(s3, bucket, obj["Key"], dest)
            n += 1
    if n and not quiet:
        print(f"  r2: pulled {n} file(s) from {PREFIX}/{key_prefix}/")
    return n


def push_file(local_path, key):
    """Copy one local file up to wake/<key>. True when it happened."""
    if not configured() or not os.path.exists(local_path):
        return False
    _upload(_client(), os.environ["R2_BUCKET"], local_path, f"{PREFIX}/{key}")
    return True


def pull_file(key, local_path):
    """Copy wake/<key> down to a local path. True when it happened.

    A missing object is not an error: it just means nothing was cached yet.
    """
    if not configured():
        return False
    try:
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        _download(_client(), os.environ["R2_BUCKET"], f"{PREFIX}/{key}", local_path)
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
