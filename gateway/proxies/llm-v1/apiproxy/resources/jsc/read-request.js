// Reads the caller's body once. Either it is refused, or a new body is built from the fields below and nothing else. A model server
// knows dozens of fields, some under two names: one that is passed on unseen can undo a limit that was checked here.
//
//   passed on, checked     model, messages (role and text only), max_tokens, temperature, stop, seed
//   read as max_tokens     max_completion_tokens, OpenAI's newer name for it. With both, the smaller one counts
//   dropped, no effect     stream: false, n: 1, user, and every field that is null
//   refused, by name       everything else: stream: true, n above 1, tools, response_format, top_p, reasoning_effort, n_predict, ...

// Characters of the whole body, about 2,000 tokens. PTL-PromptSize counts real tokens. This comes first: it keeps huge bodies away
// from the token counter, which also lets requests through when it is overloaded.
var MAX_BODY = 8000;

// The own model writes about 12 tokens a second on a CPU: a longer answer would run into the 15 s timeout.
var MAX_OWN_TOKENS = 150;
// Gemini is fast enough for more. This limits what one request can cost.
var MAX_GEMINI_TOKENS = 1024;

var FIELDS = ['model', 'messages', 'max_tokens', 'max_completion_tokens', 'temperature', 'stop', 'seed'];

function isGiven(value) {
  return value !== undefined && value !== null;
}

function parse(text) {
  try {
    var value = JSON.parse(text);
    return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
  } catch (e) {
    return null;
  }
}

function hasNoEffect(name, value) {
  return value === null || name === 'user' || (name === 'stream' && value === false) || (name === 'n' && value === 1);
}

// The name of a field that is neither passed on nor safe to drop, or null.
function unwanted(object, known) {
  for (var name in object) {
    if (known.indexOf(name) < 0 && !hasNoEffect(name, object[name])) return name;
  }
  return null;
}

// Text only: llama.cpp answers a picture with a 500, and a caller's mistake would then look like a broken model.
function cleanMessages(list) {
  if (!Array.isArray(list)) return null;
  var clean = [], asked = false;
  for (var i = 0; i < list.length; i++) {
    var one = list[i];
    if (!one || ['system', 'user', 'assistant'].indexOf(one.role) < 0 || typeof one.content !== 'string') return null;
    if (unwanted(one, ['role', 'content']) !== null) return null;
    if (one.role === 'user') asked = true;
    clean.push({ role: one.role, content: one.content });
  }
  return asked ? clean : null;
}

// The number of tokens the answer may have, or 0 if the caller asks for something else than 1 to `most`.
function answerLength(body, most) {
  var least = most;
  for (var i = 0; i < 2; i++) {
    var value = body[['max_tokens', 'max_completion_tokens'][i]];
    if (!isGiven(value)) continue;
    if (!isWhole(value) || value < 1 || value > most) return 0;
    least = Math.min(least, value);
  }
  return least;
}

function isStop(value) {
  var list = Array.isArray(value) ? value : [value];
  for (var i = 0; i < list.length; i++) {
    if (typeof list[i] !== 'string') return false;
  }
  return list.length > 0 && list.length <= 4;
}

function read(text) {
  if (text.length > MAX_BODY) return refuse('prompt_too_large', 'The request is too large.');
  var body = parse(text);
  if (!body) return refuse('invalid_request', 'The body must be a JSON object.');

  var own = body.model === OWN_MODEL;
  if (!own && !(typeof body.model === 'string' && /^gemini-[a-z0-9.\-]+$/.test(body.model))) {
    return refuse('invalid_request', 'Unknown model. GET /llm/v1/models lists the models you can use.');
  }
  if (!own && geminiModels().indexOf(body.model) < 0) {
    return refuse('not_allowed_for_product', 'Your API product does not include this model.');
  }

  var extra = unwanted(body, FIELDS);
  // The tokens are counted from the finished answer, and the application checks a whole line before anyone sees it.
  if (extra === 'stream') return refuse('invalid_request', 'Streaming is not offered. Leave out stream or set it to false.');
  if (extra !== null) {
    return refuse('invalid_request', 'This gateway does not support ' + (/^\w{1,40}$/.test(extra) ? 'the field ' + extra : 'one of the fields') + '.');
  }

  var clean = { model: body.model, messages: cleanMessages(body.messages) };
  if (!clean.messages) {
    return refuse('invalid_request', 'messages must be a list with at least one user message. Each has a role (system, user, assistant) and a text as content, nothing else.');
  }
  var most = own ? MAX_OWN_TOKENS : MAX_GEMINI_TOKENS;
  clean.max_tokens = answerLength(body, most);
  if (!clean.max_tokens) return refuse('invalid_request', 'max_tokens must be a whole number from 1 to ' + most + ' for this model.');

  if (isGiven(body.temperature)) {
    if (typeof body.temperature !== 'number' || !(body.temperature >= 0 && body.temperature <= 2)) {
      return refuse('invalid_request', 'temperature must be a number from 0 to 2.');
    }
    clean.temperature = body.temperature;
  }
  if (isGiven(body.stop)) {
    if (!isStop(body.stop)) return refuse('invalid_request', 'stop must be a text or a list of up to 4 texts.');
    clean.stop = body.stop;
  }
  if (isGiven(body.seed)) {
    if (!isWhole(body.seed) || body.seed < 0 || body.seed > 2147483647) return refuse('invalid_request', 'seed must be a whole number, 0 or more.');
    clean.seed = body.seed;
  }
  clean.stream = false;

  setRoute(own ? 'own' : 'vertex');
  context.setVariable('request.content', JSON.stringify(clean)); // from here on everybody reads what was checked above
}

context.setVariable('gateway.log.operation', 'chat-completions');
context.setVariable('gateway.quota.model', OWN_MODEL); // one token budget for all models, see LTQ-Enforce
read(String(context.getVariable('request.content') || ''));
