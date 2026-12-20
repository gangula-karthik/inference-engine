#!/usr/bin/env python3
"""k6-driven load sweep for the inkling server.

For each concurrency level: start a FRESH server (numbers drift after long
GPU uptime), warm it with one short request, scrape /metrics, run k6 for
the level's VU count, scrape /metrics again, and report the delta. The
server's Prometheus histograms give per-level TTFT/ITL quantiles (bucket
deltas exclude the warmup request); k6 gives client-side request latency
and per-request throughput.

Usage:
    python3 loadgen/run.py                          # levels 1 2 4 8
    python3 loadgen/run.py --levels 1 2 4 8 12 16 --duration 90s
    python3 loadgen/run.py --help

Requires k6 (brew install k6). Stdlib only otherwise.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def wait_ready(port, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if json.loads(get("http://127.0.0.1:%d/health" % port)).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise SystemExit("server on port %d not ready after %ds" % (port, timeout))


def chat(port, prompt, max_tokens):
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % port, data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read().decode())


def parse_metrics(text):
    """Prometheus text -> {series_key: value} (key includes labels)."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, _, val = line.rpartition(" ")
        try:
            out[key] = float(val)
        except ValueError:
            pass
    return out


def buckets(metrics, name):
    """-> sorted [(le, cumulative_count)] for a histogram series."""
    prefix = name + "_seconds_bucket{le="
    out = []
    for key, val in metrics.items():
        if key.startswith(prefix):
            le = key[len(prefix):-1].strip('"')
            out.append((float("inf") if le == "+Inf" else float(le), val))
    out.sort(key=lambda p: p[0])
    return out


def delta_buckets(before, after):
    b = dict(before)
    return [(le, c - b.get(le, 0.0)) for le, c in after]


def quantile(buckets, q):
    """Linear-interpolated quantile from cumulative buckets."""
    total = buckets[-1][1] if buckets else 0
    if total <= 0:
        return None
    target = q * total
    prev_le, prev_count = 0.0, 0.0
    for le, count in buckets:
        if count >= target:
            if count == prev_count:
                return le
            frac = (target - prev_count) / (count - prev_count)
            return prev_le + (le - prev_le) * frac
        prev_le, prev_count = le, count
    return buckets[-1][0]


def counter(metrics, name):
    return metrics.get(name, 0.0)


def run_level(args, level, port, k6, log_dir):
    print("== level %d VUs (port %d): starting server" % (level, port), flush=True)
    log_path = os.path.join(log_dir, "server_%dvu.log" % level)
    log = open(log_path, "w")
    server = subprocess.Popen(
        [args.binary, "serve", "--model", args.model, "--port", str(port)],
        stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        wait_ready(port)
        chat(port, "Warm up: reply with the single word ready.", 8)
        before = parse_metrics(get("http://127.0.0.1:%d/metrics" % port))

        env = dict(os.environ,
                   BASE_URL="http://127.0.0.1:%d" % port,
                   VUS=str(level), DURATION=args.duration,
                   PROMPT_TOKENS=str(args.prompt_tokens),
                   MAX_TOKENS=str(args.max_tokens),
                   SEED=str(1000 + level),
                   SUMMARY_FILE=os.path.join(log_dir, "k6_%dvu.json" % level))
        print("   running k6 (%s VUs, %s)" % (level, args.duration), flush=True)
        t0 = time.monotonic()
        proc = subprocess.run(
            [k6, "run", "--quiet", os.path.join(ROOT, "loadgen", "chat.js")],
            env=env, cwd=ROOT)
        wall = time.monotonic() - t0
        if proc.returncode != 0:
            print("   WARNING: k6 exited %d" % proc.returncode, flush=True)

        after = parse_metrics(get("http://127.0.0.1:%d/metrics" % port))
        return summarize(level, wall, before, after, env["SUMMARY_FILE"])
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        log.close()
        print("   server stopped", flush=True)


def summarize(level, wall, before, after, k6_summary_path):
    ttft = delta_buckets(buckets(before, "inkling_ttft"), buckets(after, "inkling_ttft"))
    itl = delta_buckets(buckets(before, "inkling_itl"), buckets(after, "inkling_itl"))
    step = delta_buckets(buckets(before, "inkling_step"), buckets(after, "inkling_step"))
    k6 = {}
    if os.path.exists(k6_summary_path):
        with open(k6_summary_path) as f:
            k6 = json.load(f)

    def delta(name):
        return counter(after, name) - counter(before, name)

    completion_tokens = delta("inkling_completion_tokens_total")
    row = {
        "vus": level,
        "wall_seconds": round(wall, 1),
        "requests": int(delta("inkling_requests_total")),
        "failed": int(delta("inkling_requests_failed_total")),
        "completion_tokens": int(completion_tokens),
        "total_tokens_per_second": round(completion_tokens / wall, 1) if wall else None,
        "client_request_seconds": k6.get("request_seconds"),
        "client_tokens_per_second": k6.get("tokens_per_second"),
        "chat_failures": k6.get("chat_failures"),
        "server_ttft_seconds": {
            "p50": quantile(ttft, 0.50), "p95": quantile(ttft, 0.95),
            "p99": quantile(ttft, 0.99)},
        "server_itl_seconds": {
            "p50": quantile(itl, 0.50), "p95": quantile(itl, 0.95),
            "p99": quantile(itl, 0.99)},
        "server_step_seconds": {
            "p50": quantile(step, 0.50), "p95": quantile(step, 0.95),
            "p99": quantile(step, 0.99)},
        "steps": int(delta("inkling_steps_total")),
        "kv_blocks_used": int(after.get("inkling_kv_blocks_used", 0)),
        "kv_blocks_free": int(after.get("inkling_kv_blocks_free", 0)),
        "sessions": int(after.get("inkling_sessions", 0)),
    }
    return row


def fmt(v, spec=".2f"):
    return format(v, spec) if v is not None else "-"


def print_table(rows):
    header = ["VUs", "reqs", "fail", "tok/s", "req p50", "req p95",
              "TTFT p50", "TTFT p95", "ITL p50", "ITL p95", "step p50",
              "KV used"]
    print("\n%-5s %6s %5s %7s %8s %8s %8s %8s %8s %8s %8s %8s" % tuple(header))
    for r in rows:
        c = r["client_request_seconds"] or {}
        print("%-5d %6d %5d %7.1f %8s %8s %8s %8s %8s %8s %8s %8d" % (
            r["vus"], r["requests"], r["failed"],
            r["total_tokens_per_second"] or 0.0,
            fmt(c.get("p50")), fmt(c.get("p95")),
            fmt(r["server_ttft_seconds"]["p50"]),
            fmt(r["server_ttft_seconds"]["p95"]),
            fmt(r["server_itl_seconds"]["p50"]),
            fmt(r["server_itl_seconds"]["p95"]),
            fmt(r["server_step_seconds"]["p50"]),
            r["kv_blocks_used"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8],
                    help="concurrency levels to sweep (default 1 2 4 8)")
    ap.add_argument("--duration", default="60s", help="per-level k6 duration")
    ap.add_argument("--cooldown", type=float, default=0.0,
                    help="idle seconds between levels; sustained GPU load "
                         "degrades later levels, so rest between them")
    ap.add_argument("--prompt-tokens", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--port", type=int, default=8930, help="base port")
    ap.add_argument("--binary", default=os.path.join(ROOT, "build-int", "inkling"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "Inkling-2-Mini-MLX-4bit"))
    ap.add_argument("--out", default=os.path.join(ROOT, "loadgen", "results.json"))
    args = ap.parse_args()

    k6 = shutil.which("k6")
    if not k6:
        raise SystemExit("k6 not found; install it with: brew install k6")
    if not os.path.exists(args.binary):
        raise SystemExit("server binary not found: %s" % args.binary)

    log_dir = os.path.join(ROOT, "loadgen", "logs")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    rows = []
    for i, level in enumerate(args.levels):
        if i and args.cooldown > 0:
            print("   cooling down %.0fs" % args.cooldown, flush=True)
            time.sleep(args.cooldown)
        rows.append(run_level(args, level, args.port + i, k6, log_dir))

    print_table(rows)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print("\nwrote %s" % os.path.relpath(args.out, ROOT))


if __name__ == "__main__":
    main()
