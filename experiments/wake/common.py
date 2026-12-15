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
import subprocess
import sys
import time
from datetime import datetime, timezone

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is in requirements, but do not die without it
    def tqdm(it, **kw):
        return it

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(ROOT, "cache")


def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


class Run:
    """One execution of one gate, with its own folder on disk."""

    def __init__(self, name, config=None):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.name = name
        self.dir = os.path.join(RUNS, f"{stamp}_{name}")
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(CACHE, exist_ok=True)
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
            }
        )
        self.save_json("config.json", self.config)
        self.log.info("config %s", json.dumps(self.config, default=str))
        print(f"\n  WAKE {name}   {self.dir}\n")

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

        os.makedirs(RUNS, exist_ok=True)
        index = os.path.join(RUNS, "index.csv")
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
