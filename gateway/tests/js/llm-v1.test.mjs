// The scripts of llm-v1, with a stand-in for Apigee's `context`. No packages and no emulator:
//
//     node gateway/tests/js/llm-v1.test.mjs
//
// Node is not Apigee's engine (Rhino), so this checks what the scripts decide, not that Apigee runs them.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const BUNDLE = new URL('../../proxies/llm-v1/apiproxy/', import.meta.url);
const FOLDER = new URL('resources/jsc/', BUNDLE);
const MODELS = 'verifyapikey.VA-ServiceKey.apiproduct.llm-models';

/** Runs a Javascript policy: the files its XML names, in that order. Returns every flow variable afterwards. As in Apigee, one that is
    not set reads as null. */
function run(policy, variables) {
  const xml = fs.readFileSync(new URL(`policies/${policy}.xml`, BUNDLE), 'utf8');
  const files = [...xml.matchAll(/<(?:IncludeURL|ResourceURL)>jsc:\/\/(.+?)</g)].map((match) => match[1]);
  assert.ok(files.length, policy);
  const all = { ...variables };
  const context = { getVariable: (name) => all[name] ?? null, setVariable: (name, value) => { all[name] = value; } };
  const sandbox = vm.createContext({ context });
  for (const file of files) vm.runInContext(fs.readFileSync(new URL(file, FOLDER), 'utf8'), sandbox, { filename: file });
  return all;
}

const code = (after) => after['gateway.error.code'] ?? null;
const sent = (after) => JSON.parse(after['request.content']);
const chat = (more = {}) => JSON.stringify({ model: 'cricket-commentary', messages: [{ role: 'user', content: 'hi' }], ...more });
const read = (body, models = 'cricket-commentary, gemini-3.5-flash-lite') => run('JS-ReadRequest', { 'request.content': body, [MODELS]: models });

const GOOD = JSON.stringify({
  model: 'cricket-commentary', choices: [{ message: { content: 'x' } }], usage: { prompt_tokens: 140, completion_tokens: 40, total_tokens: 180 },
});
const NO_COMPLETION = ['<html>', '', null, '{"unexpected": true}', '{"choices": []}'];

test('plain ES5, because Rhino does not know all of the newer syntax', () => {
  for (const file of fs.readdirSync(FOLDER)) {
    const source = fs.readFileSync(new URL(file, FOLDER), 'utf8').replace(/\/\/.*$/gm, '');
    assert.doesNotMatch(source, /\b(let|const|class|async|await)\b|=>|`|\.\.\.|\?\.|\?\?/, file);
  }
});

test('read-request: which model a request is for', () => {
  assert.equal(read(chat())['llm.route'], 'own');
  assert.equal(read(chat(), null)['llm.route'], 'own', 'the own model needs no entry in the product');
  assert.equal(read(chat({ model: 'gemini-3.5-flash-lite' }))['llm.route'], 'vertex');
  assert.equal(code(read(chat({ model: 'gemini-3.8-flash' }))), 'not_allowed_for_product');
  assert.equal(code(read(chat({ model: 'gemini-3.5-flash-lite' }), null)), 'not_allowed_for_product');
  for (const model of ['gpt-5', '', null, 5, 'gemini-', 'gemini-x/../y', 'google/gemini-3.5-flash-lite']) {
    assert.equal(code(read(chat({ model }))), 'invalid_request', String(model));
  }
});

test('read-request: broken, streaming and oversized requests are refused', () => {
  const user = { role: 'user', content: 'hi' };
  for (const body of ['', 'null', '[]', '{', '5', '"x"', '{"model":"cricket-commentary"}']) assert.equal(code(read(body)), 'invalid_request', body);
  const messages = [[], 'x', [null], ['hi'], [{ content: 'x' }], [{ role: 'user' }], [{ role: 'tool', content: 'x' }], [{ role: ['user'], content: 'x' }],
    [{ role: 'system', content: 'only this' }], [{ ...user, tool_calls: [] }], [user, { role: 'user', content: null }],
    [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,xx' } }] }], [{ role: 'user', content: [{ type: 'text', text: 'x' }] }]];
  for (const list of messages) assert.equal(code(read(chat({ messages: list }))), 'invalid_request', JSON.stringify(list));
  for (const stream of [true, 1, 'yes']) {
    const after = read(chat({ stream }));
    assert.equal(code(after), 'invalid_request');
    assert.match(after['gateway.error.message'], /Streaming/);
  }
  assert.equal(code(read(chat({ messages: [{ role: 'user', content: 'a'.repeat(9000) }] }))), 'prompt_too_large');
});

test('read-request: the length of an answer has a limit, under both names of the field', () => {
  assert.equal(sent(read(chat())).max_tokens, 150);
  assert.equal(sent(read(chat({ max_tokens: 80 }))).max_tokens, 80);
  assert.equal(sent(read(chat({ max_completion_tokens: 80 }))).max_tokens, 80);
  assert.equal(sent(read(chat({ max_tokens: 80, max_completion_tokens: 60 }))).max_tokens, 60);
  assert.equal(sent(read(chat({ max_tokens: 80, max_completion_tokens: null }))).max_tokens, 80);
  for (const wrong of [151, 0, -1, 1.5, '80', true, [80], {}, 1e9]) {
    for (const more of [{ max_tokens: wrong }, { max_completion_tokens: wrong }, { max_tokens: 80, max_completion_tokens: wrong }, { max_tokens: wrong, max_completion_tokens: 80 }]) {
      assert.equal(code(read(chat(more))), 'invalid_request', JSON.stringify(more));
    }
  }
  const gemini = { model: 'gemini-3.5-flash-lite' };
  assert.equal(sent(read(chat(gemini))).max_tokens, 1024);
  assert.equal(sent(read(chat({ ...gemini, max_tokens: 1024 }))).max_tokens, 1024);
  assert.equal(code(read(chat({ ...gemini, max_tokens: 1025 }))), 'invalid_request');
});

test('read-request: only known fields reach a model', () => {
  const all = { max_tokens: 60, temperature: 0.7, seed: 3, stop: ['\n'], stream: false };
  assert.deepEqual(sent(read(chat(all))), JSON.parse(chat(all)));
  const without = sent(read(chat({ max_tokens: 60, n: 1, user: 'someone', tools: null, stream: null })));
  assert.deepEqual(without, JSON.parse(chat({ max_tokens: 60, stream: false })));
  const refused = { n: 2, tools: [], tool_choice: 'auto', response_format: { type: 'json_object' }, top_p: 0.5, logprobs: true, reasoning_effort: 'high', extra_body: {},
    n_predict: 4000, grammar: 'x', cache_prompt: false, chat_template_kwargs: {}, stream_options: {} };
  for (const model of ['cricket-commentary', 'gemini-3.5-flash-lite']) {
    for (const [name, value] of Object.entries(refused)) {
      const after = read(chat({ model, [name]: value }));
      assert.equal(code(after), 'invalid_request', name);
      assert.ok(after['gateway.error.message'].includes(`the field ${name}.`), name);
    }
  }
  assert.doesNotMatch(read(chat({ '"<b>': 1 }))['gateway.error.message'], /<b>/, 'an odd name is not repeated');
  for (const more of [{ temperature: -1 }, { temperature: 3 }, { temperature: '0.5' }, { stop: 5 }, { stop: [] }, { stop: [1] }, { stop: ['a', 'b', 'c', 'd', 'e'] },
    { seed: 1.5 }, { seed: -1 }, { seed: 'x' }]) {
    assert.equal(code(read(chat(more))), 'invalid_request', JSON.stringify(more));
  }
  assert.equal(sent(read(chat({ temperature: 0, stop: 'x' }))).temperature, 0, 'the application asks for 0');
});

test('read-request: a field that is there twice means the same to everybody afterwards', () => {
  const twice = '{"model":"gemini-9","model":"cricket-commentary","messages":[{"role":"user","content":"é ✓"}]}';
  assert.deepEqual(sent(read(twice)), { model: 'cricket-commentary', messages: [{ role: 'user', content: 'é ✓' }], max_tokens: 150, stream: false });
});

test('read-request: one token budget, whatever model is asked for', () => {
  for (const model of ['cricket-commentary', 'gemini-3.5-flash-lite']) assert.equal(read(chat({ model }))['gateway.quota.model'], 'cricket-commentary');
});

/** What judge-own-answer.js makes of an answer; status 0 = there was none, after `seconds`. */
function judge(status, content, { seconds = 1, ...more } = {}) {
  const after = run('JS-JudgeOwnAnswer', {
    'llm.route': 'own', 'config.own_llm_audience': 'https://own-llm.example.com',
    'client.received.end.timestamp': 1_800_000_000_000, 'system.timestamp': 1_800_000_000_000 + seconds * 1000,
    ...(status ? { 'ownAnswer.status.code': status, 'ownAnswer.content': content } : {}), ...more,
  });
  const pause = after['llm.own_failed'] === 'true' ? 'now' : after['llm.own_timed_out'] === 'true' ? 'second time' : 'no';
  return { verdict: { route: after['llm.route'], pause, code: code(after) }, reason: after['gateway.error.fault'], after };
}
const GEMINI = (pause) => ({ route: 'vertex-failover', pause, code: null });
const REFUSED = (error) => ({ route: 'own', pause: 'no', code: error });

test('judge-own-answer: a good answer is used', () => {
  const { verdict, reason, after } = judge(200, GOOD);
  assert.deepEqual([verdict, reason], [{ route: 'own', pause: 'no', code: null }, undefined]);
  assert.deepEqual([after['gateway.log.prompt_tokens'], after['gateway.log.completion_tokens'], after['gateway.log.total_tokens']], ['140', '40', '180']);
  assert.equal(after['gateway.log.model'], 'cricket-commentary');
});

test('judge-own-answer: broken or not reachable: Gemini answers, and the pause starts at once', () => {
  for (const status of [0, 302, 500, 502, 503, 504]) assert.deepEqual(judge(status, 'x').verdict, GEMINI('now'), String(status));
  for (const content of NO_COMPLETION) assert.deepEqual(judge(200, content).verdict, GEMINI('now'), String(content));
  const { reason, after } = judge(503, 'x');
  assert.deepEqual([reason, after['gateway.error.backend_status']], ['own model answered HTTP 503', '503']);
  assert.equal(judge(0, null, { seconds: 3.5 }).reason, 'own model could not be reached');
});

test('judge-own-answer: a token count that cannot be true makes the answer unusable', () => {
  const usage = (total_tokens) => JSON.stringify({ ...JSON.parse(GOOD), usage: { prompt_tokens: 140, completion_tokens: 40, total_tokens } });
  for (const total of [undefined, null, 0, -180, 1.5, '180', 1025, 1e12]) {
    const { verdict, after } = judge(200, usage(total));
    assert.deepEqual(verdict, GEMINI('now'), String(total));
    assert.equal(after['gateway.log.total_tokens'], undefined);
  }
  for (const total of [1, 1024]) assert.equal(judge(200, usage(total)).verdict.route, 'own');
});

test('judge-own-answer: a timeout starts the pause only at the second time, a full model never', () => {
  for (const seconds of [15, 18]) assert.deepEqual(judge(0, null, { seconds }).verdict, GEMINI('second time'));
  for (const status of [408, 429]) assert.deepEqual(judge(status, 'x').verdict, GEMINI('no'));
});

test('judge-own-answer: during the pause Gemini answers, and the pause does not start again', () => {
  assert.deepEqual(judge(0, null, { 'llm.own_down': 'own model answered HTTP 503' }).verdict, GEMINI('no'));
});

test('judge-own-answer: a second model of our own takes over where the settings name one, by the same rules', () => {
  const second = { 'config.backup_llm_audience': 'https://backup.example.com' };
  const backup = (pause) => ({ route: 'backup-failover', pause, code: null });
  assert.deepEqual(judge(503, 'x', second).verdict, backup('now'));
  assert.deepEqual(judge(429, 'x', second).verdict, backup('no'));
  assert.deepEqual(judge(0, null, { seconds: 16, ...second }).verdict, backup('second time'));
  assert.deepEqual(judge(0, null, { 'llm.own_down': 'x', ...second }).verdict, backup('no'));
  assert.equal(judge(200, GOOD, second).verdict.route, 'own');
  assert.deepEqual(judge(503, 'x', { 'config.backup_llm_audience': 'none' }).verdict, GEMINI('now'));
});

test('backup-request: the same request under the name of the backup model', () => {
  const got = sent(run('JS-BackupRequest', { 'request.content': chat({ max_tokens: 80 }), 'config.backup_llm_model': 'second' }));
  assert.deepEqual(got, { model: 'second', messages: [{ role: 'user', content: 'hi' }], max_tokens: 80 });
});

test('judge-own-answer: a mistake of the caller is refused', () => {
  for (const status of [400, 413, 422]) {
    const { verdict, after } = judge(status, 'secret');
    assert.deepEqual(verdict, REFUSED('invalid_request'), String(status));
    assert.doesNotMatch(after['gateway.error.message'], /secret/);
  }
});

test('judge-own-answer: a mistake in our own set-up is refused too, and not hidden behind Gemini', () => {
  for (const status of [401, 403, 404]) assert.deepEqual(judge(status, 'x').verdict, REFUSED('upstream_error'), String(status));
  for (const audience of [null, '']) {
    for (const down of [null, 'x']) assert.deepEqual(judge(200, GOOD, { 'config.own_llm_audience': audience, 'llm.own_down': down }).verdict, REFUSED('upstream_error'));
  }
});

test('read-vertex-answer', () => {
  const after = run('JS-ReadVertexAnswer', { 'response.content': GOOD });
  assert.deepEqual([after['gateway.log.total_tokens'], code(after)], ['180', null]);
  const odd = run('JS-ReadVertexAnswer', { 'response.content': GOOD.replace('"total_tokens":180', '"total_tokens":-180') });
  assert.deepEqual([odd['gateway.log.total_tokens'], code(odd)], [undefined, null], 'the answer is good, but nothing is subtracted from the budget');
  for (const content of NO_COMPLETION) assert.equal(code(run('JS-ReadVertexAnswer', { 'response.content': content })), 'upstream_error');
});

test('vertex-request: the model name, and as little thinking as the model allows', () => {
  const vertex = (route, body, model = 'gemini-3.5-flash-lite') =>
    sent(run('JS-VertexRequest', { 'llm.route': route, 'request.content': body, 'config.vertex_model': model }));
  for (const model of ['gemini-3.5-flash-lite', 'google/gemini-3.5-flash-lite']) {
    const got = vertex('vertex-failover', chat(), model);
    assert.deepEqual([got.model, got.reasoning_effort], ['google/gemini-3.5-flash-lite', 'minimal']);
  }
  const other = vertex('vertex', chat({ model: 'gemini-3.8-flash' }));
  assert.deepEqual([other.model, other.reasoning_effort], ['google/gemini-3.8-flash', 'low']);
});

test('list-models: only what this service may ask for', () => {
  const names = (models) => JSON.parse(run('JS-ListModels', { [MODELS]: models })['response.content']).data.map((m) => m.id);
  assert.deepEqual(names('cricket-commentary, gemini-3.5-flash-lite,,x'), ['cricket-commentary', 'gemini-3.5-flash-lite']);
  assert.deepEqual(names(null), ['cricket-commentary']);
});

test('the steps and cache keys of the pause and of the memory of a first timeout', () => {
  const read = (file) => fs.readFileSync(new URL(file, BUNDLE), 'utf8');
  const steps = [...read('proxies/default.xml').matchAll(/<Name>([^<]+)<\/Name>/g)].map((match) => match[1]);
  const order = ['LC-OwnModelDown', 'SC-OwnModel', 'JS-JudgeOwnAnswer', 'LC-OwnModelSlow', 'PC-OwnModelDown', 'PC-OwnModelSlow'];
  assert.deepEqual(steps.filter((name) => order.includes(name)), order);
  // a note that is written under one key and read under another would never be found
  const key = (policy) => /<CacheKey>[^]*<\/Scope>/.exec(read(`policies/${policy}.xml`))[0];
  assert.equal(key('LC-OwnModelDown'), key('PC-OwnModelDown'));
  assert.equal(key('LC-OwnModelSlow'), key('PC-OwnModelSlow'));
  assert.notEqual(key('PC-OwnModelDown'), key('PC-OwnModelSlow'));
});

test('the API product fits what the proxy and its policies ask for', () => {
  const product = JSON.parse(fs.readFileSync(new URL('../../../products/llm-internal.json', BUNDLE), 'utf8'));
  const paths = product.operationGroup.operationConfigs.map((config) => `${config.operations[0].methods} ${config.operations[0].resource}`);
  assert.deepEqual(paths, ['POST /chat/completions', 'GET /models']);
  // LLMTokenQuota refuses every call unless an LLM operation has the name it is given, and a limit there replaces llmQuota, so both must be the same
  const [llm, ...others] = product.llmOperationGroup.operationConfigs;
  assert.deepEqual([llm.apiSource, llm.llmTokenQuota, others], ['llm-v1', { limit: product.llmQuota, interval: product.llmQuotaInterval, timeUnit: product.llmQuotaTimeUnit }, []]);
  assert.deepEqual(llm.llmOperations, [{ resource: '/chat/completions', model: read(chat())['gateway.quota.model'], methods: ['POST'] }]);
  // the burst limit must not refuse what the plan allows
  const perSecond = Number(/<Rate>(\d+)ps</.exec(fs.readFileSync(new URL('policies/SA-Service.xml', BUNDLE), 'utf8'))[1]);
  assert.deepEqual([product.quotaInterval, product.quotaTimeUnit], ['1', 'minute']);
  assert.ok(perSecond >= Number(product.quota) / 60, `${perSecond} a second`);
});
