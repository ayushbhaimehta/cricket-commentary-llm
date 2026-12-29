// Shared by the scripts of this proxy. Apigee runs them in Rhino: plain ES5 only.

var OWN_MODEL = 'cricket-commentary';

// The step RF-Refuse after the script raises the error, sf-errors-v1 writes the answer. The message goes to the caller.
function refuse(code, message) {
  context.setVariable('gateway.error.code', code);
  context.setVariable('gateway.error.message', message);
}

// Decides the RouteRule and the X-LLM-Route header: own, vertex, vertex-failover or backup-failover. Never read from the caller or a
// model.
function setRoute(route) {
  context.setVariable('llm.route', route);
  context.setVariable('gateway.log.route', route);
}

// The Gemini models of the caller's API product: its attribute "llm-models", names separated by commas. The own model needs no
// entry, and a product without the attribute gets no Gemini. This is not asked when Gemini stands in for the own model: that is
// the gateway's decision, not the caller's.
function geminiModels() {
  var names = String(context.getVariable('verifyapikey.VA-ServiceKey.apiproduct.llm-models') || '').split(',');
  var gemini = [];
  for (var i = 0; i < names.length; i++) {
    var name = names[i].trim();
    if (/^gemini-/.test(name)) gemini.push(name);
  }
  return gemini;
}

function isWhole(value) {
  return typeof value === 'number' && isFinite(value) && Math.floor(value) === value;
}

// The parsed answer of a model, or null when it is not a chat completion.
function completion(text) {
  try {
    var answer = JSON.parse(text);
    return answer.choices[0].message ? answer : null;
  } catch (e) {
    return null;
  }
}

// What the model says it used, or 0 if that is missing or cannot be true.
function totalTokens(answer) {
  var total = answer.usage && answer.usage.total_tokens;
  return isWhole(total) && total > 0 ? total : 0;
}

// For sf-log-v1. The total is also what LTQ-Count adds, so without a believable one there is nothing to count.
function noteUsage(answer) {
  var usage = answer.usage || {};
  var counts = { prompt_tokens: usage.prompt_tokens, completion_tokens: usage.completion_tokens, total_tokens: totalTokens(answer) || null };
  for (var name in counts) {
    // as text, or it may become 180.0
    if (isWhole(counts[name]) && counts[name] >= 0) context.setVariable('gateway.log.' + name, counts[name].toFixed(0));
  }
  context.setVariable('gateway.log.model', String(answer.model || '').replace(/[^A-Za-z0-9._:\/@\-]/g, ''));
}
