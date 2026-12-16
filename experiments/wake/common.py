"""Run folders, logging, progress bars and result tables.

Everything a gate writes goes into one folder per run:

    runs/20261214-181530_gate0/
        config.json    what was run, with versions
        run.log        every detail, however long
        results.json   machine readable results
        results.md     the tables you read
        *.csv          per-item tables

The console stays short on purpose. Detail goes to run.log, progress goes to
one bar at a time, and only the final tables are printed.
"""

import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is in requirements, but do not die without it
    def tqdm(it, **kw):
        return it

# Where things live. These stay on the local disk of whatever machine is
# running, and survive the session by being copied to R2 (see wake/r2.py).
# Set them when the local disk is not where you want the writing to happen,
# for example a RunPod network volume:
#
#   os.environ["WAKE_CACHE"] = "/workspace/wake/cache"
#   os.environ["WAKE_RUNS"]  = "/workspace/wake/runs"
#
# These are read every time, not once at import, so a notebook can set the
# environment variables in any cell without worrying about import order.
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def root():
    return os.environ.get("WAKE_HOME") or _HERE


def runs_dir():
    return os.environ.get("WAKE_RUNS") or os.path.join(root(), "runs")


def cache_dir():
    return os.environ.get("WAKE_CACHE") or os.path.join(root(), "cache")


def machine():
    """What we are running on. Recorded so a result can be traced to a box."""
    info = {"host": platform.node(), "device": "cpu", "gpu": None, "vram_gb": None}
    try:
        import torch

        if torch.cuda.is_available():
            i = torch.cuda.current_device()
            info["device"] = "cuda"
            info["gpu"] = torch.cuda.get_device_name(i)
            info["vram_gb"] = round(
                torch.cuda.get_device_properties(i).total_memory / 1e9, 1
            )
    except Exception:  # torch is optional: Gate 0 does not need it
        pass
    return info


def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root(), stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


class Run:
    """One execution of one gate, with its own folder on disk."""

    def __init__(self, name, config=None):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.name = name
        runs = runs_dir()
        self.dir = os.path.join(runs, f"{stamp}_{name}")
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(cache_dir(), exist_ok=True)
        self.runs = runs
        self.started = time.time()
        self.tables = []

        self.log = logging.getLogger(f"wake.{name}.{stamp}")
        self.log.setLevel(logging.DEBUG)
        self.log.handlers.clear()
        self.log.propagate = False
        fh = logging.FileHandler(os.path.join(self.dir, "run.log"), encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.log.addHandler(fh)

        self.config = dict(config or {})
        self.config.update(
            {
                "run": name,
                "started_utc": stamp,
                "git_sha": _git_sha(),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "machine": machine(),
                "runs_dir": runs,
                "cache_dir": cache_dir(),
            }
        )
        self.save_json("config.json", self.config)
        self.log.info("config %s", json.dumps(self.config, default=str))
        m = self.config["machine"]
        where = m["gpu"] or m["device"]
        print(f"\n  WAKE {name}   {where}   {self.dir}\n")

    def path(self, filename):
        return os.path.join(self.dir, filename)

    def save_json(self, filename, obj):
        with open(self.path(filename), "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, default=str)

    def save_csv(self, filename, headers, rows):
        with open(self.path(filename), "w", encoding="utf-8", newline="") as fh:
            fh.write(",".join(str(h) for h in headers) + "\n")
            for r in rows:
                fh.write(",".join("" if v is None else str(v) for v in r) + "\n")
        self.log.info("wrote %s (%d rows)", filename, len(rows))

    def table(self, title, headers, rows, note=None):
        """Record a table. Printed at the end, and saved to results.md."""
        self.tables.append({"title": title, "headers": headers, "rows": rows, "note": note})
        self.log.info("table %s\n%s", title, _render(headers, rows))

    def progress(self, iterable, desc, total=None):
        return tqdm(
            iterable,
            desc=f"  {desc}",
            total=total,
            leave=False,
            ncols=78,
            bar_format="{desc} {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt} {rate_fmt}{postfix}",
        )

    def finish(self, status, summary, results=None):
        """Print the tables, write results, append to the run index."""
        elapsed = time.time() - self.started
        if results is not None:
            self.save_json("results.json", results)

        lines = [f"# WAKE {self.name}", "", f"- run: `{os.path.basename(self.dir)}`",
                 f"- status: **{status}**", f"- elapsed: {elapsed/60:.1f} min",
                 f"- summary: {summary}", ""]
        for t in self.tables:
            lines += [f"## {t['title']}", "", _render(t["headers"], t["rows"]), ""]
            if t["note"]:
                lines += [t["note"], ""]
        text = "\n".join(lines)
        with open(self.path("results.md"), "w", encoding="utf-8") as fh:
            fh.write(text)

        print()
        for t in self.tables:
            print(f"  {t['title']}")
            print(_indent(_render(t["headers"], t["rows"])))
            if t["note"]:
                print(f"  {t['note']}")
            print()
        print(f"  status: {status}   {summary}")
        print(f"  elapsed: {elapsed/60:.1f} min")
        print(f"  results: {self.path('results.md')}\n")

        os.makedirs(self.runs, exist_ok=True)
        index = os.path.join(self.runs, "index.csv")
        new = not os.path.exists(index)
        with open(index, "a", encoding="utf-8", newline="") as fh:
            if new:
                fh.write("run_dir,gate,status,minutes,git_sha,summary\n")
            safe = summary.replace(",", ";")
            fh.write(
                f"{os.path.basename(self.dir)},{self.name},{status},"
                f"{elapsed/60:.1f},{self.config['git_sha']},{safe}\n"
            )
        self.log.info("finished status=%s summary=%s", status, summary)

        # Colab and RunPod disks do not survive the session, so the run goes
        # to R2 as soon as it is complete. Does nothing when R2 is not set up.
        try:
            from wake import r2

            if r2.configured():
                name = os.path.basename(self.dir)
                r2.push(self.dir, f"runs/{name}")
                r2.push_file(index, "runs/index.csv")
        except Exception as exc:  # never lose a finished run to an upload error
            self.log.warning("r2 upload failed: %s", exc)
            print(f"  r2: upload failed ({exc}). Results are still on disk.")


def mean_ci(values, alpha=0.05, draws=2000, seed=0):
    """Average of a list, with a 95% confidence interval around it.

    The interval says where the true average would fall if we repeated the
    whole thing. It is found by the bootstrap: draw a new sample of the same
    size from these numbers, with repeats allowed, take its average, do that
    a few thousand times, and read off the middle 95% of those averages.

    Pure Python on purpose, because Gate 0 runs with no other libraries.
    Returns (mean, low, high); low and high are None for fewer than 3 values,
    where an interval would be made up rather than measured.
    """
    values = list(values)
    n = len(values)
    if n == 0:
        return (float("nan"), None, None)
    point = sum(values) / n
    if n < 3:
        return (point, None, None)
    rng = random.Random(seed)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)
    )
    lo = means[int(draws * alpha / 2)]
    hi = means[min(draws - 1, int(draws * (1 - alpha / 2)))]
    return (point, lo, hi)


def pm(mean_low_high, places=1):
    """Format (mean, low, high) as "12.3 [10.1, 14.5]" for a table cell."""
    point, lo, hi = mean_low_high
    if lo is None:
        return f"{point:.{places}f}"
    return f"{point:.{places}f} [{lo:.{places}f}, {hi:.{places}f}]"


def _render(headers, rows):
    cols = [str(h) for h in headers]
    body = [["" if v is None else str(v) for v in r] for r in rows]
    width = [max(len(cols[i]), *(len(r[i]) for r in body)) if body else len(cols[i])
             for i in range(len(cols))]
    out = ["| " + " | ".join(c.ljust(width[i]) for i, c in enumerate(cols)) + " |",
           "|" + "|".join("-" * (w + 2) for w in width) + "|"]
    for r in body:
        out.append("| " + " | ".join(r[i].ljust(width[i]) for i in range(len(cols))) + " |")
    return "\n".join(out)


def _indent(text, pad="    "):
    return "\n".join(pad + line for line in text.splitlines())
