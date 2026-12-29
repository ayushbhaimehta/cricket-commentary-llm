// Only for a 2xx from Vertex AI or the backup model. For any other status Apigee raises the error itself, and sf-errors-v1 knows what it means.

var answer = completion(context.getVariable('response.content'));
if (answer) {
  noteUsage(answer);
} else {
  refuse('upstream_error', 'The model gave an unusable answer.');
}
