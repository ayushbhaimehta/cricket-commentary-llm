// GET /models in OpenAI's shape: what this service may ask for, not everything that exists.

context.setVariable('gateway.log.operation', 'models');

var names = [OWN_MODEL].concat(geminiModels());
var data = [];
for (var i = 0; i < names.length; i++) {
  data.push({ id: names[i], object: 'model', created: 0, owned_by: names[i] === OWN_MODEL ? 'own' : 'google' });
}
context.setVariable('response.content', JSON.stringify({ object: 'list', data: data }));
