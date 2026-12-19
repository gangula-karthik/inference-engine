#!/usr/bin/env python3
"""KV-cache benchmark harness for the inkling server.

Runs against an already-running server (start it separately, e.g.:
    inkling serve --port 8906
) and measures the scenarios that the KV-cache rewrite targets:

  1. prefill-scaling : cold-prefill TTFT for ~250 / ~1000 / ~4000 token
                       prompts (distinct text per run, decode afterwards
                       to sample ITL).
  2. multi-turn      : TTFT of a follow-up turn that shares its prefix with
                       an earlier request, vs that earlier request's TTFT.
                       Detects whether prefix reuse helps at all.
  3. concurrency     : 4 simultaneous streaming requests, per-request
                       TTFT/ITL plus total wall time.

Prompt token counts are obtained from post-hoc max_tokens=1 probes so the
timed requests stay cold (no duplicate prompt is ever sent before the
measurement it would pollute).

Usage:
    python3 scripts/bench_cache.py [--host H] [--port P] [--json OUT.json]

Stdlib only; no third-party dependencies.
"""

import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _url(host, port, path):
    return "http://{}:{}{}".format(host, port, path)


def wait_ready(host, port, timeout=600):
    """Poll /health until the model is loaded (server reports 200+ok only then)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(_url(host, port, "/health"),
                                        timeout=30) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1.0)
    raise SystemExit("server at {}:{} not ready after {}s".format(host, port, timeout))


def chat_nonstreaming(host, port, messages, max_tokens, timeout=1800):
    """Send a non-streaming completion; return the parsed response JSON."""
    body = json.dumps({
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        _url(host, port, "/v1/chat/completions"), data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def chat_streaming(host, port, messages, max_tokens, timeout=1800):
    """Send a streaming completion; return timing of each content chunk.

    Returns dict with:
      ttft      -- seconds from request start to first content chunk
      itls      -- list of inter-chunk intervals (seconds)
      tokens    -- number of content chunks received
      wall      -- seconds from request start to [DONE]
      text      -- concatenated content
    """
    body = json.dumps({
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }).encode()
    req = urllib.request.Request(
        _url(host, port, "/v1/chat/completions"), data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    ttft = None
    times = []
    text_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            content = (choices[0].get("delta") or {}).get("content") or ""
            if not content:
                continue  # role header chunk or empty delta
            now = time.monotonic()
            if ttft is None:
                ttft = now - t0
            else:
                times.append(now)
            text_parts.append(content)
    wall = time.monotonic() - t0
    # intervals between consecutive content-chunk arrivals
    arrivals = ([t0 + ttft] if ttft is not None else []) + times
    itls = [b - a for a, b in zip(arrivals, arrivals[1:])]
    return {
        "ttft": ttft,
        "itls": itls,
        "tokens": len(arrivals),
        "wall": wall,
        "text": "".join(text_parts),
    }


def probe_prompt_tokens(host, port, messages):
    """Exact prompt token count via a max_tokens=1 non-streaming request."""
    resp = chat_nonstreaming(host, port, messages, max_tokens=1)
    return resp["usage"]["prompt_tokens"]

# ---------------------------------------------------------------------------
# Prompt generation (deterministic, varied prose -- not repeated characters)
# ---------------------------------------------------------------------------

_SUBJECTS = [
    "the harbor pilot", "a field biologist", "the night-shift engineer",
    "a cartographer", "the observatory crew", "a railway dispatcher",
    "the lighthouse keeper", "a soil scientist", "the tunnel inspector",
    "a beekeeper", "the archivist", "a glaciologist",
]
_VERBS = [
    "logged", "measured", "sketched", "confirmed", "revised", "flagged",
    "catalogued", "traced", "calibrated", "annotated", "cross-checked",
    "reconstructed",
]
_OBJECTS = [
    "the tide gauge readings", "a burst of radio noise", "the sediment cores",
    "an unlisted footpath", "the failing bearing", "a slow pressure drop",
    "the moth survey transects", "an abandoned survey marker",
    "the frost patterns on the rail", "a colony of tide-pool anemones",
    "the margin notes in a 1908 ledger", "the drift of the glacier terminus",
]
_PLACES = [
    "along the northern breakwater", "outside Kiruna", "near the old ropeworks",
    "beneath the viaduct", "at the edge of the salt marsh", "upstream of the weir",
    "behind the turbine hall", "past the second lock gate", "on the levee road",
    "under the canal bridge",
]
_TAILS = [
    "and filed the result without comment",
    "but nobody expected the pattern to hold",
    "which took most of the morning to verify",
    "so the logbook entry runs two pages long",
    "although the instrument kept disagreeing",
    "and the backup measurement agreed to within a percent",
    "which the review board later questioned",
    "so the schedule slipped by a week",
]
_SENTENCE_TEMPLATES = [
    "{s} {v} {o} {p}, {t}.",
    "Early in the season, {s} {v} {o} {p}.",
    "According to the ledger, {s} {v} {o} {p}, {t}.",
    "When the weather cleared, {s} {v} {o} {p}.",
    "{s} {v} {o} {p}; the note ends there.",
    "Nobody had asked, but {s} {v} {o} {p}.",
]


def generate_prompt(seed, target_tokens):
    """Deterministic varied prose of roughly `target_tokens` BPE tokens.

    English prose runs roughly 1.3 tokens per word, so target word count
    is scaled accordingly; the exact token count is reported separately by
    the post-hoc probe.
    """
    rng = random.Random(seed)
    target_words = int(target_tokens / 1.3)
    words = 0
    parts = []
    while words < target_words:
        paragraph = []
        for _ in range(rng.randint(4, 7)):
            template = rng.choice(_SENTENCE_TEMPLATES)
            sentence = template.format(
                s=rng.choice(_SUBJECTS), v=rng.choice(_VERBS),
                o=rng.choice(_OBJECTS), p=rng.choice(_PLACES),
                t=rng.choice(_TAILS))
            paragraph.append(sentence)
            words += len(sentence.split())
        parts.append(" ".join(paragraph))
    return "\n\n".join(parts)


SYSTEM_MSG = {"role": "system", "content": "You are a helpful assistant."}

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    k = max(0, min(len(sorted_vals) - 1, int(round(p / 100.0 * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def itl_stats(itls):
    if not itls:
        return None, None
    s = sorted(itls)
    return statistics.mean(s), percentile(s, 99)

# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def scenario_prefill_scaling(host, port, targets, max_decode):
    """Cold-prefill TTFT/ITL for prompts of increasing length."""
    rows = []
    for i, target in enumerate(targets):
        prompt = generate_prompt(seed=1000 + i, target_tokens=target)
        messages = [SYSTEM_MSG, {"role": "user", "content": prompt}]
        # Timed request first (cold), exact token count probed afterwards.
        r = chat_streaming(host, port, messages, max_tokens=max_decode)
        tok = probe_prompt_tokens(host, port, messages)
        mean_itl, p99_itl = itl_stats(r["itls"])
        tok_s = (r["tokens"] - 1) / sum(r["itls"]) if r["itls"] else None
        rows.append({
            "scenario": "prefill-scaling", "prompt_tokens": tok,
            "ttft_s": r["ttft"], "itl_mean_s": mean_itl, "itl_p99_s": p99_itl,
            "decode_tok_s": tok_s, "decode_tokens": r["tokens"],
        })
    return rows


def scenario_multi_turn(host, port, target, max_decode):
    """Same conversation twice; second request appends one user turn."""
    prompt = generate_prompt(seed=2000, target_tokens=target)
    conv1 = [SYSTEM_MSG, {"role": "user", "content": prompt}]

    r1 = chat_streaming(host, port, conv1, max_tokens=max_decode)
    conv2 = conv1 + [
        {"role": "assistant", "content": r1["text"]},
        {"role": "user",
         "content": "In two sentences, summarize the observations above."},
    ]
    r2 = chat_streaming(host, port, conv2, max_tokens=max_decode)

    # Token counts probed after both timed requests.
    tok1 = probe_prompt_tokens(host, port, conv1)
    tok2 = probe_prompt_tokens(host, port, conv2)
    return [{
        "scenario": "multi-turn/req1", "prompt_tokens": tok1,
        "ttft_s": r1["ttft"], "itl_mean_s": None, "itl_p99_s": None,
        "decode_tok_s": None, "decode_tokens": r1["tokens"],
    }, {
        "scenario": "multi-turn/req2(+1 turn)", "prompt_tokens": tok2,
        "ttft_s": r2["ttft"], "itl_mean_s": None, "itl_p99_s": None,
        "decode_tok_s": None, "decode_tokens": r2["tokens"],
    }]


def scenario_concurrency(host, port, n_requests, target, max_decode):
    """N simultaneous streaming requests with distinct prompts."""
    prompts = [generate_prompt(seed=3000 + i, target_tokens=target)
               for i in range(n_requests)]
    messages_list = [[SYSTEM_MSG, {"role": "user", "content": p}] for p in prompts]
    results = [None] * n_requests
    errors = [None] * n_requests

    def worker(i):
        try:
            results[i] = chat_streaming(host, port, messages_list[i],
                                        max_tokens=max_decode)
        except Exception as e:  # noqa: BLE001 - record and continue
            errors[i] = repr(e)

    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_requests)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0

    rows = []
    for i in range(n_requests):
        if errors[i]:
            print("  request {} FAILED: {}".format(i, errors[i]), file=sys.stderr)
            continue
        r = results[i]
        mean_itl, p99_itl = itl_stats(r["itls"])
        rows.append({
            "scenario": "concurrency/req{}".format(i),
            "prompt_tokens": probe_prompt_tokens(host, port, messages_list[i]),
            "ttft_s": r["ttft"], "itl_mean_s": mean_itl, "itl_p99_s": p99_itl,
            "decode_tok_s": (r["tokens"] - 1) / sum(r["itls"]) if r["itls"] else None,
            "decode_tokens": r["tokens"],
        })
    rows.append({
        "scenario": "concurrency/wall({} reqs)".format(n_requests),
        "prompt_tokens": None, "ttft_s": wall, "itl_mean_s": None,
        "itl_p99_s": None, "decode_tok_s": None, "decode_tokens": None,
    })
    return rows

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def fmt(v, spec="{:8.3f}"):
    return "n/a".rjust(len(spec.format(0))) if v is None else spec.format(v)


def print_summary(rows):
    header = "{:28s} {:>10s} {:>10s} {:>10s} {:>10s} {:>9s} {:>8s}".format(
        "scenario", "prompt_tok", "ttft_s", "itl_mean", "itl_p99",
        "tok/s", "n_out")
    print(header)
    print("-" * len(header))
    for r in rows:
        print("{:28s} {:>10s} {} {} {} {} {:>8s}".format(
            r["scenario"],
            "-" if r["prompt_tokens"] is None else str(r["prompt_tokens"]),
            fmt(r["ttft_s"]),
            fmt(r["itl_mean_s"]),
            fmt(r["itl_p99_s"]),
            fmt(r["decode_tok_s"], "{:9.2f}"),
            "-" if r["decode_tokens"] is None else str(r["decode_tokens"]),
        ))


def main():
    ap = argparse.ArgumentParser(description="inkling KV-cache benchmark harness")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8906)
    ap.add_argument("--json", default=None,
                    help="optional path to write raw results as JSON")
    ap.add_argument("--prefill-targets", type=int, nargs="+",
                    default=[250, 1000, 4000],
                    help="target prompt sizes (tokens) for prefill scaling")
    ap.add_argument("--multi-turn-target", type=int, default=1000,
                    help="target prompt size for the multi-turn scenario")
    ap.add_argument("--concurrent-requests", type=int, default=4)
    ap.add_argument("--concurrency-target", type=int, default=250)
    ap.add_argument("--max-decode", type=int, default=48,
                    help="generated tokens per streaming request")
    args = ap.parse_args()

    print("bench_cache: waiting for server at {}:{} ...".format(args.host, args.port))
    wait_ready(args.host, args.port)

    # Warm-up: compile Metal kernels / spin up slots with a tiny request so
    # the first measured scenario is not paying one-time startup costs.
    print("warm-up request ...")
    chat_nonstreaming(args.host, args.port,
                      [SYSTEM_MSG, {"role": "user", "content": "Hello."}],
                      max_tokens=2)

    rows = []
    print("scenario 1/3: prefill scaling {} ...".format(args.prefill_targets))
    rows += scenario_prefill_scaling(args.host, args.port,
                                     args.prefill_targets, args.max_decode)
    print("scenario 2/3: multi-turn prefix reuse ...")
    rows += scenario_multi_turn(args.host, args.port,
                                args.multi_turn_target,
                                max_decode=min(16, args.max_decode))
    print("scenario 3/3: concurrency ({} simultaneous) ...".format(
        args.concurrent_requests))
    rows += scenario_concurrency(args.host, args.port,
                                 args.concurrent_requests,
                                 args.concurrency_target,
                                 max_decode=min(32, args.max_decode))

    print()
    print_summary(rows)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=2)
        print("\nraw results written to {}".format(args.json))


if __name__ == "__main__":
    main()
