// The backup model of our own gets the request that was meant for the first one, under its own name: the answer repeats that name, and
// the application tells its client who really wrote the line.

var body = JSON.parse(context.getVariable('request.content'));
body.model = String(context.getVariable('config.backup_llm_model') || 'backup-llm');
context.setVariable('request.content', JSON.stringify(body));
