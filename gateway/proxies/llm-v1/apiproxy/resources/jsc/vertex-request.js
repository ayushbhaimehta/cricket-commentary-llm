// Changes the body for Vertex AI's OpenAI-compatible endpoint. The own model never sees these changes.

// Gemini thinks before it writes, and the thinking counts against max_tokens: with the 80 tokens the application allows, the
// answer could be empty. So the gateway sets the least thinking, and read-request.js refuses a caller's own reasoning_effort. These
// models accept "minimal". For the others "low" is the lowest, which can still use up a short answer: do not choose one of them as
// vertex-model.
// docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking, "Supported thinking levels by model"
var MINIMAL = /^gemini-(3-flash-preview|3\.1-flash-lite|3\.5-flash|3\.5-flash-lite|3\.6-flash|helium)$/;

var body = JSON.parse(context.getVariable('request.content'));
var failover = context.getVariable('llm.route') === 'vertex-failover';
var model = String(failover ? context.getVariable('config.vertex_model') : body.model).replace(/^google\//, '');

body.model = 'google/' + model;
body.reasoning_effort = MINIMAL.test(model) ? 'minimal' : 'low';
context.setVariable('request.content', JSON.stringify(body));
