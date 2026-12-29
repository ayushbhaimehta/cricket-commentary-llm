// After SC-OwnModel: does the caller get this answer, an error, or the same request answered by the backup? And if the own model failed,
// is it taken out of use for 30 seconds?
//
//   what happened                              the caller gets       out of use for 30 s
//   a chat completion                          it
//   400, 413, 422: the caller's mistake        400                   no
//   other 4xx, no audience: our own set-up     502                   no
//   429, 408: it is full                       the backup's answer   no, a free slot can come any moment
//   no answer in 15 s                          the backup's answer   only at the second time within 30 s: it may be this one request
//   5xx, unreachable, a senseless answer       the backup's answer   at once
//
// Not seen here: a failed Google sign-in or a bad certificate. With continueOnError Apigee leaves fault.name empty (measured), so they
// look like an unreachable model, and the backup answers. They show as a steady failover in the log. After every deployment the
// first answer must therefore say X-LLM-Route: own.

// The slot of the own model: prompt and answer together cannot be longer.
var SLOT = 1024;

// Seconds since the request came in. A connection that fails does so within 3 s, a timeout takes at least 15 s; the rest of the
// gateway needs far less than the difference. The callout itself reports both in the same way.
var TIMEOUT_FROM = 12;

// For sf-log-v1. An answered request then shows a failover route, no error code, and why. No quotes: it becomes JSON.
function reason(text) {
  context.setVariable('gateway.error.fault', 'own model ' + text.replace(/[^\w ,.\-]/g, ''));
}

function setUpWrongly(text) {
  reason(text);
  refuse('upstream_error', 'The model could not be called.');
}

// The backup is Gemini, or a second model of our own where the settings name one (KVM-GatewayConfig).
function failOver() {
  var own = String(context.getVariable('config.backup_llm_audience') || 'none') !== 'none';
  setRoute(own ? 'backup-failover' : 'vertex-failover');
}

(function () {
  // Going to the backup here would hide the mistake, and pay for it. So these are refused, during a pause as well.
  if (!context.getVariable('config.own_llm_audience')) return setUpWrongly('has no audience in gateway-config');
  if (context.getVariable('llm.own_down')) {
    reason('skipped, it failed in the last 30 seconds');
    return failOver();
  }

  var status = Number(context.getVariable('ownAnswer.status.code')) || 0; // 0: no answer at all
  if (status >= 200 && status < 300) {
    var answer = completion(context.getVariable('ownAnswer.content'));
    if (answer && totalTokens(answer) >= 1 && totalTokens(answer) <= SLOT) return noteUsage(answer);
    reason('gave no usable chat completion');
  } else if (status) {
    context.setVariable('gateway.error.backend_status', String(status)); // also for sf-log-v1
    reason('answered HTTP ' + status);
    if (status === 400 || status === 413 || status === 422) { // the backup would get the same faulty request
      return refuse('invalid_request', 'The model refused the request: check its fields and its length.');
    }
    // Cloud Run answers 429 when no instance is free. The caller's own limits were checked before.
    if (status === 429 || status === 408) return failOver();
    if (status >= 400 && status < 500) return setUpWrongly('answered HTTP ' + status);
  } else {
    var waited = (Number(context.getVariable('system.timestamp')) - Number(context.getVariable('client.received.end.timestamp'))) / 1000;
    if (waited >= TIMEOUT_FROM) {
      reason('took too long');
      context.setVariable('llm.own_timed_out', 'true'); // LC-OwnModelSlow finds out whether it is the second time
      return failOver();
    }
    reason('could not be reached');
  }
  context.setVariable('llm.own_failed', 'true'); // PC-OwnModelDown leaves the note
  failOver();
})();
