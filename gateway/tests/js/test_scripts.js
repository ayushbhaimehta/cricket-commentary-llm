// The scripts of sf-errors-v1 and commentary-v1 without Apigee: which fault becomes which answer, and what counts as too large.
//
//     node gateway/tests/js/test_scripts.js        Node 18 or later, no packages
//
// The fault names and statuses are those of the error reference of each Apigee policy. That Apigee really sends them is for the
// emulator tests to show.
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const test = require('node:test');
const vm = require('vm');

const GATEWAY = path.join(__dirname, '..', '..');
const read = file => fs.readFileSync(path.join(GATEWAY, file), 'utf8');
const ERRORS = read('sharedflows/sf-errors-v1/sharedflowbundle/resources/jsc/errors.js');
const BODY_SIZE = read('proxies/commentary-v1/apiproxy/resources/jsc/body-size.js');

// Runs a script like Apigee does: flow variables in, flow variables out.
function run(script, variables, properties = {}) {
  const all = { ...variables };
  const context = {
    getVariable: name => (name in all ? all[name] : null),
    setVariable: (name, value) => { all[name] = value; },
  };
  vm.runInNewContext(script, { context, properties });
  return all;
}

// The same without the prefix, which every result of errors.js has.
function classify(variables) {
  const all = run(ERRORS, variables);
  return Object.fromEntries(Object.entries(all).filter(([n]) => n.startsWith('gateway.error.')).map(([n, v]) => [n.slice(14), v]));
}

const fault = (name, status, more = {}) => classify({ 'fault.name': name, 'error.status.code': status, ...more });

const FAULTS = [
  // fault.name, Apigee's status, auth_kind, our status, our code
  ['SpikeArrestViolation', 429, 'token', 429, 'rate_limited'],
  ['QuotaViolation', 500, 'token', 429, 'request_quota_exceeded'],
  ['LLMTokenQuotaViolation', 429, 'token', 429, 'token_quota_exceeded'],
  ['PromptTokenLimitViolation', 429, 'api_key', 400, 'prompt_too_large'],
  ['InvalidAccessToken', 401, 'token', 401, 'invalid_token'],
  ['invalid_access_token', 401, 'token', 401, 'invalid_token'],
  ['keymanagement.service.access_token_expired', 401, 'token', 401, 'invalid_token'],
  ['InvalidJWTSignature', 401, 'token', 401, 'invalid_token'],
  ['SomethingNew', 401, 'token', 401, 'invalid_token'],
  ['SomethingNew', 401, 'client', 401, 'invalid_client'],
  ['SomethingNew', 401, 'api_key', 401, 'invalid_api_key'],
  ['SomethingNew', 401, null, 401, 'invalid_token'],
  ['InsufficientScope', 403, 'token', 403, 'insufficient_scope'],
  ['insufficient_scope', 403, 'token', 403, 'insufficient_scope'],
  ['InvalidAPICallAsNoApiProductMatchFound', 401, 'token', 403, 'not_allowed_for_product'],
  ['InvalidApiKeyForGivenResource', 401, 'api_key', 403, 'not_allowed_for_product'],
  ['FailedToResolveAPIKey', 401, 'api_key', 401, 'invalid_api_key'],
  ['InvalidApiKey', 401, 'api_key', 401, 'invalid_api_key'],
  ['DeveloperStatusNotActive', 401, 'api_key', 401, 'invalid_api_key'],
  ['invalid_client-app_not_approved', 401, 'client', 401, 'invalid_client'],
  ['invalid_client', 401, 'client', 401, 'invalid_client'],
  ['InvalidClientIdentifier', 500, 'client', 401, 'invalid_client'],
  ['UnSupportedGrantType', 500, 'client', 400, 'invalid_request'],
  ['InvalidRequest', 400, 'client', 400, 'invalid_request'],
  ['JWTSigningFailed', 401, 'client', 502, 'upstream_error'],
  ['Failed', 400, 'token', 400, 'invalid_request'], // OASValidation of a request
  ['Failed', 500, 'token', 502, 'upstream_error'], // OASValidation of an answer
  ['GatewayTimeout', 504, 'token', 504, 'upstream_timeout'],
  ['APITimedOut', 504, 'token', 504, 'upstream_timeout'],
  ['ServiceUnavailable', 503, 'token', 503, 'upstream_unavailable'],
  ['NoActiveTargets', 503, 'token', 503, 'upstream_unavailable'],
  ['SslHandshakeFailed', 503, 'token', 503, 'upstream_unavailable'],
  ['UnexpectedEOFAtTarget', 502, 'token', 502, 'upstream_error'],
  ['RequestTimeOut', 408, 'token', 400, 'invalid_request'],
  ['TooBigBody', 413, 'token', 400, 'invalid_request'], // the client's
  ['TooBigBody', 502, 'token', 502, 'upstream_error'], // the backend's
  ['FailedToResolveModelName', 400, 'token', 502, 'upstream_error'],
  ['MessageTemplateExtractionFailed', 400, 'token', 502, 'upstream_error'],
  ['ScriptExecutionFailed', 500, 'token', 502, 'upstream_error'],
  ['GoogleTokenGenerationFailure', 500, 'token', 502, 'upstream_error'],
  ['RouteFailed', 500, 'token', 502, 'upstream_error'],
  [null, null, 'token', 502, 'upstream_error'],
];
const BACKEND = [
  [400, 400, 'invalid_request'], [413, 400, 'invalid_request'], [422, 400, 'invalid_request'],
  [401, 502, 'upstream_error'], [403, 502, 'upstream_error'], [404, 502, 'upstream_error'],
  [429, 503, 'upstream_unavailable'], [503, 503, 'upstream_unavailable'], [504, 504, 'upstream_timeout'],
  [500, 502, 'upstream_error'], [502, 502, 'upstream_error'],
];

test('every fault gets the status and code of the design', () => {
  const all = [...FAULTS, ...BACKEND.map(([status, ...rest]) => ['ErrorResponseCode', status, 'token', ...rest])];
  for (const [name, from, kind, status, code] of all) {
    const error = fault(name, from, { auth_kind: kind });
    const label = `${name} ${from} ${kind}`;
    assert.deepStrictEqual([error.status, error.code], [String(status), code], label);
    assert.ok(error.message, label);
    assert.strictEqual(/^[1-9]\d*$/.test(error.retry_after || ''), status === 429, `Retry-After, ${label}`);
    if (status === 401) assert.ok(error.www_authenticate, `WWW-Authenticate, ${label}`);
  }
});

test('a proxy can raise its own error', () => {
  const own = classify({ 'fault.name': 'RaiseFault', 'error.status.code': 400, 'gateway.error.code': 'invalid_request', 'gateway.error.message': 'Mine.', 'gateway.error.fault': 'my reason' });
  assert.deepStrictEqual([own.status, own.code, own.message, own.fault], ['400', 'invalid_request', 'Mine.', 'my reason']);
  for (const unknown of ['no_such_code', 'constructor']) {
    assert.strictEqual(classify({ 'fault.name': 'RaiseFault', 'gateway.error.code': unknown }).code, 'upstream_error');
  }
});

test('every code a proxy raises is known here, with the same status', () => {
  let seen = 0;
  for (const proxy of fs.readdirSync(path.join(GATEWAY, 'proxies'))) {
    const folder = path.join(GATEWAY, 'proxies', proxy, 'apiproxy', 'policies');
    for (const file of fs.existsSync(folder) ? fs.readdirSync(folder) : []) {
      const xml = fs.readFileSync(path.join(folder, file), 'utf8');
      const code = /<Name>gateway\.error\.code<\/Name>\s*<Value>([^<]*)</.exec(xml);
      const status = /<StatusCode>(\d+)</.exec(xml);
      if (!code || !status) continue;
      seen += 1;
      const error = classify({ 'gateway.error.code': code[1] });
      assert.deepStrictEqual([error.code, error.status], [code[1], status[1]], `${proxy} ${file}`);
    }
  }
  assert.ok(seen > 5, `only ${seen} found`);
});

test('Retry-After follows the quota that was hit', () => {
  const now = Date.now();
  const near = (value, wanted) => assert.ok(Math.abs(Number(value) - wanted) <= 1, `${value}, not ${wanted}`);
  near(fault('QuotaViolation', 500, { 'ratelimit.Q-Requests.expiry.time': now + 42000 }).retry_after, 42);
  near(fault('LLMTokenQuotaViolation', 429, { token_quota_policy: 'Mine', 'ratelimit.Mine.expiry.time': now + 3600000 }).retry_after, 3600);
  // without a usable time
  assert.strictEqual(fault('QuotaViolation', 500, { 'ratelimit.Q-Requests.expiry.time': now - 5000 }).retry_after, '60');
  near(fault('LLMTokenQuotaViolation', 429).retry_after, 86400 - Math.floor(now / 1000) % 86400);
  assert.strictEqual(fault('SpikeArrestViolation', 429).retry_after, '1');
});

test('a schema error names the place and nothing the client or Apigee wrote', () => {
  const reason = `OASValidation OAS-Request with resource "oas://commentary.yaml": failed with reason: "[ERROR - [Path '/delivery/outcome'] Instance value ("my text") not found in enum: [], ERROR - [Path '/match_context/over'] no match, ERROR - [Path '/x y'] com.example.SomeException]"`;
  const { message } = fault('Failed', 400, { 'fault.reason': reason });
  assert.ok(message.endsWith('Look at: /delivery/outcome, /match_context/over.'), message);
  assert.doesNotMatch(message, /my text|OAS|Exception/);
});

test('a second call keeps the first result', () => {
  assert.strictEqual(run(ERRORS, run(ERRORS, { 'fault.name': 'QuotaViolation', 'error.status.code': 500 }))['gateway.error.code'], 'request_quota_exceeded');
});

test('the token endpoint gets the error names of RFC 6749', () => {
  const oauth = (name, status, more) => fault(name, status, { auth_kind: 'client', 'gateway.error.shape': 'oauth', ...more });
  for (const [name, from, status, error] of [
    ['InvalidClientIdentifier', 500, 401, 'invalid_client'], ['invalid_client', 401, 401, 'invalid_client'], ['InvalidAccessToken', 401, 401, 'invalid_client'],
    ['UnSupportedGrantType', 500, 400, 'unsupported_grant_type'], ['invalid_scope', 400, 400, 'invalid_scope'], ['InvalidRequest', 400, 400, 'invalid_request'],
    ['SpikeArrestViolation', 429, 429, 'temporarily_unavailable'], ['JWTSigningFailed', 401, 502, 'server_error'], ['APITimedOut', 504, 504, 'server_error'],
  ]) {
    const answer = oauth(name, from);
    assert.deepStrictEqual([answer.status, answer.oauth_error], [String(status), error], name);
    if (status === 401) assert.match(answer.www_authenticate, /^Basic /);
    if (status === 429) assert.strictEqual(answer.retry_after, '1');
    assert.match(answer.message, /^[\x20-\x21\x23-\x5b\x5d-\x7e]+$/, 'characters RFC 6749 allows in error_description');
  }
  const own = oauth('RaiseFault', 400, { 'gateway.error.code': 'invalid_request', 'gateway.error.oauth_error': 'invalid_scope', 'gateway.error.message': 'say "no" \\ é' });
  assert.deepStrictEqual([own.oauth_error, own.message], ['invalid_scope', 'say  no     ']);
  assert.strictEqual(fault('invalid_client', 401, { auth_kind: 'client' }).oauth_error, undefined, 'only where it is switched on');
});

test('a body is too large above 8192 bytes of UTF-8', () => {
  for (const letter of ['a', 'é', 'क', '😀']) { // 1, 2, 3 and 4 bytes
    const most = Math.floor(8192 / Buffer.byteLength(letter));
    for (const [count, large] of [[0, 'false'], [most, 'false'], [most + 1, 'true']]) {
      const result = run(BODY_SIZE, { 'request.content': letter.repeat(count) }, { maxBytes: '8192' });
      assert.strictEqual(result['gateway.request.too_large'], large, `${count} times ${letter}`);
    }
  }
});

test('no header of the backend reaches a client by itself', () => {
  const allowed = ['Content-Type', 'Content-Length', 'Cache-Control', 'Date', 'X-Request-Id', 'X-Guardrail', 'Retry-After', 'WWW-Authenticate', 'Allow'];
  const steps = xml => [...xml.matchAll(/<Name>([\w-]+)<\/Name>/g)].map(match => match[1]);
  const endpoint = read('proxies/commentary-v1/apiproxy/proxies/default.xml');
  const good = steps(/<PostFlow[^]*?<Response>([^]*?)<\/Response>/.exec(endpoint)[1]);
  const bad = steps(read('sharedflows/sf-errors-v1/sharedflowbundle/sharedflows/default.xml')).filter(name => name.startsWith('AM-'));
  for (const [folder, names] of [['proxies/commentary-v1/apiproxy', good], ['sharedflows/sf-errors-v1/sharedflowbundle', bad]]) {
    const policies = names.map(name => read(`${folder}/policies/${name}.xml`).replace(/<!--[^]*?-->/g, ''));
    assert.match(policies[0], /<Remove>\s*<Headers\/>\s*<\/Remove>\s*<Set>/, `${names[0]} must first remove every header`);
    for (const [, name] of policies.join('').matchAll(/<Header name="([^"]+)"/g)) assert.ok(allowed.includes(name), `${name} is not on the list`);
  }
});

test('only what Rhino understands: ES5', () => {
  for (const script of [ERRORS, BODY_SIZE]) assert.doesNotMatch(script.replace(/\/\/.*$/gm, ''), /=>|\b(let|const|class)\s|`/);
});
