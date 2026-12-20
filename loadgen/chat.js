// k6 load driver for the inkling server. Sends non-streaming chat
// completions with deterministic, varied prose prompts; per-token timing
// (TTFT/ITL) comes from the server's /metrics endpoint, which the
// loadgen/run.py wrapper scrapes around each run.
//
// Standalone use:
//   k6 run -e BASE_URL=http://127.0.0.1:8900 -e VUS=4 -e DURATION=60s chat.js
//
// Env:
//   BASE_URL       server base URL          (default http://127.0.0.1:8900)
//   VUS            concurrent virtual users (default 1)
//   DURATION       scenario duration        (default 60s)
//   PROMPT_TOKENS  approximate prompt size  (default 300)
//   MAX_TOKENS     generation cap           (default 128)
//   SEED           prompt seed base         (default 42)
//   SUMMARY_FILE   write a JSON summary to this path

import http from 'k6/http';
import { check } from 'k6';
import { Trend, Rate } from 'k6/metrics';

const requestSeconds = new Trend('chat_request_seconds', true);
const completionTokens = new Trend('chat_completion_tokens');
const tokensPerSecond = new Trend('chat_tokens_per_second', true);
const failures = new Rate('chat_failures');

const BASE_URL = __ENV.BASE_URL || 'http://127.0.0.1:8900';
const VUS = Number(__ENV.VUS || 1);
const DURATION = __ENV.DURATION || '60s';
const PROMPT_TOKENS = Number(__ENV.PROMPT_TOKENS || 300);
const MAX_TOKENS = Number(__ENV.MAX_TOKENS || 128);
const SEED = Number(__ENV.SEED || 42);

export const options = {
  scenarios: {
    load: { executor: 'constant-vus', vus: VUS, duration: DURATION },
  },
};

const SUBJECTS = [
  'the harbor pilot', 'a field biologist', 'the night-shift engineer',
  'a cartographer', 'the observatory crew', 'a railway dispatcher',
  'the lighthouse keeper', 'a soil scientist', 'the tunnel inspector',
];
const VERBS = [
  'logged', 'measured', 'sketched', 'confirmed', 'revised', 'flagged',
  'catalogued', 'traced', 'calibrated', 'annotated', 'cross-checked',
];
const OBJECTS = [
  'the tide gauge readings', 'a burst of radio noise', 'the sediment cores',
  'an unlisted footpath', 'the failing bearing', 'a slow pressure drop',
  'the moth survey transects', 'an abandoned survey marker',
  'the frost patterns on the rail', 'a colony of tide-pool anemones',
];
const PLACES = [
  'along the northern breakwater', 'outside Kiruna', 'near the old ropeworks',
  'beneath the viaduct', 'at the edge of the salt marsh', 'upstream of the weir',
  'behind the turbine hall', 'past the second lock gate', 'on the levee road',
];
const TAILS = [
  'and filed the result without comment',
  'but nobody expected the pattern to hold',
  'which took most of the morning to verify',
  'so the logbook entry runs two pages long',
  'although the instrument kept disagreeing',
  'and the backup measurement agreed to within a percent',
  'so the schedule slipped by a week',
];

function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function generatePrompt(seed, targetTokens) {
  const rnd = mulberry32(seed);
  const pick = (arr) => arr[Math.floor(rnd() * arr.length)];
  const targetWords = Math.round(targetTokens / 1.3);
  const parts = [];
  let words = 0;
  while (words < targetWords) {
    const sentences = [];
    const n = 4 + Math.floor(rnd() * 4);
    for (let i = 0; i < n; i++) {
      const s = `${pick(SUBJECTS)} ${pick(VERBS)} ${pick(OBJECTS)} ${pick(PLACES)}, ${pick(TAILS)}.`;
      sentences.push(s);
      words += s.split(' ').length;
    }
    parts.push(sentences.join(' '));
  }
  return parts.join('\n\n');
}

export default function () {
  const seed = (SEED + __VU * 1000003 + __ITER) | 0;
  const prompt =
    generatePrompt(seed, PROMPT_TOKENS) +
    '\n\nSummarize the observations above in one short paragraph.';
  const body = JSON.stringify({
    messages: [
      { role: 'system', content: 'You are a helpful assistant.' },
      { role: 'user', content: prompt },
    ],
    max_tokens: MAX_TOKENS,
    stream: false,
  });
  const res = http.post(`${BASE_URL}/v1/chat/completions`, body, {
    headers: { 'Content-Type': 'application/json' },
    timeout: '600s',
  });
  const ok = check(res, {
    'status 200': (r) => r.status === 200,
    'has usage': (r) => r.status === 200 && r.json('usage.completion_tokens') !== undefined,
  });
  failures.add(!ok);
  if (!ok) return;
  const usage = res.json('usage');
  const seconds = res.timings.duration / 1000;
  requestSeconds.add(seconds);
  completionTokens.add(usage.completion_tokens);
  tokensPerSecond.add(usage.completion_tokens / seconds);
}

function pick(data, name) {
  const m = data.metrics[name];
  if (!m) return null;
  if (m.type === 'trend') {
    const v = m.values;
    return { avg: v.avg, p50: v.med, p95: v['p(95)'], max: v.max, count: v.count };
  }
  return m.values;
}

export function handleSummary(data) {
  const summary = {
    vus: VUS,
    duration: DURATION,
    prompt_tokens: PROMPT_TOKENS,
    max_tokens: MAX_TOKENS,
    requests: data.metrics.http_reqs ? data.metrics.http_reqs.values.count : 0,
    chat_failures: data.metrics.chat_failures
      ? data.metrics.chat_failures.values.rate
      : null,
    request_seconds: pick(data, 'chat_request_seconds'),
    completion_tokens: pick(data, 'chat_completion_tokens'),
    tokens_per_second: pick(data, 'chat_tokens_per_second'),
  };
  const lines = [
    `VUs=${VUS} duration=${DURATION} requests=${summary.requests}`,
    `chat_failures=${summary.chat_failures === null ? 'n/a' : (summary.chat_failures * 100).toFixed(1) + '%'}`,
  ];
  if (summary.request_seconds) {
    lines.push(
      `request_seconds p50=${summary.request_seconds.p50.toFixed(2)} ` +
        `p95=${summary.request_seconds.p95.toFixed(2)} max=${summary.request_seconds.max.toFixed(2)}`,
    );
  }
  if (summary.tokens_per_second) {
    lines.push(
      `per-request tok/s p50=${summary.tokens_per_second.p50.toFixed(1)} ` +
        `p95=${summary.tokens_per_second.p95.toFixed(1)}`,
    );
  }
  const text = `k6 level summary\n${lines.join('\n')}\n`;
  const outputs = { stdout: text };
  if (__ENV.SUMMARY_FILE) {
    outputs[__ENV.SUMMARY_FILE] = JSON.stringify(summary, null, 2);
  }
  return outputs;
}
