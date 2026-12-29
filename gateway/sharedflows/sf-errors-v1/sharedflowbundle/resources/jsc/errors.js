// Finds the code of gateway/DESIGN.md for a fault. The interface is described in sf-errors-v1.xml.
// Apigee runs this in Rhino: plain ES5 only.

// code: [status, standard message]
var CODES = {
  invalid_request: [400, 'The request is not valid. Compare it with the API description.'],
  prompt_too_large: [400, 'The prompt is too large.'],
  invalid_token: [401, 'The access token is missing, wrong or expired. Get a new one and send the request again.'],
  invalid_client: [401, 'The client id or the client secret is wrong, or the client is not active.'],
  invalid_api_key: [401, 'The API key is missing, wrong or not active.'],
  insufficient_scope: [403, 'The access token does not have the scope this operation needs.'],
  not_allowed_for_product: [403, 'Your API product does not include this operation.'],
  not_found: [404, 'There is nothing at this path.'],
  method_not_allowed: [405, 'This path does not support this method.'],
  rate_limited: [429, 'Too many requests at once. Wait for the number of seconds in Retry-After.'],
  request_quota_exceeded: [429, 'The number of requests in your plan is used up. Wait for the number of seconds in Retry-After.'],
  token_quota_exceeded: [429, 'The number of model tokens in your plan is used up. Wait for the number of seconds in Retry-After.'],
  upstream_error: [502, 'The service failed. You can send the request again.'],
  upstream_unavailable: [503, 'The service cannot be reached at the moment. Try again later.'],
  upstream_timeout: [504, 'The service took too long. You can send the request again.']
};

var AUTH = 'auth'; // stands for the 401 code that fits the caller's auth_kind
var AUTH_CODES = { token: 'invalid_token', client: 'invalid_client', api_key: 'invalid_api_key' };

// Fault names from the error reference of each policy. Compared without upper and lower case, spaces, "-" and "_": Apigee writes
// the same fault as InvalidAccessToken and as invalid_access_token, depending on which part of it noticed.
var FAULTS = {
  // SpikeArrest, Quota, LLMTokenQuota, PromptTokenLimit
  spikearrestviolation: 'rate_limited',
  quotaviolation: 'request_quota_exceeded',
  llmtokenquotaviolation: 'token_quota_exceeded',
  prompttokenlimitviolation: 'prompt_too_large', // used as a limit per request here, not as a rate
  failedtoextractuserprompt: 'invalid_request',
  // The proxies give LLMTokenQuota a fixed model name, so these two are mistakes of ours. They arrive with status 400.
  failedtoresolvemodelname: 'upstream_error',
  messagetemplateextractionfailed: 'upstream_error',
  failedtoresolvetokenusagecount: 'upstream_error',

  // OAuthV2: checking a token
  invalidaccesstoken: 'invalid_token',
  accesstokenexpired: 'invalid_token',
  accesstokennotapproved: 'invalid_token',
  failedtoresolveaccesstoken: 'invalid_token',
  failedtoresolvetoken: 'invalid_token',
  invalidjwtsignature: 'invalid_token',
  jwtdecodingfailed: 'invalid_token',
  jwtalgorithmmismatch: 'invalid_token',
  invalidvalueforjwtalgorithm: 'invalid_token',
  missingmandatoryclaimsinjwt: 'invalid_token',
  invalidtypeinjwtheader: 'invalid_token',
  insufficientscope: 'insufficient_scope',

  // OAuthV2: making a token
  invalidclient: 'invalid_client',
  invalidclientidentifier: 'invalid_client', // arrives with status 500
  unauthorizedclient: 'invalid_client',
  failedtoresolveclientid: 'invalid_client',
  unsupportedgranttype: 'invalid_request', // arrives with status 500
  invalidscope: 'invalid_request',
  // Our own signing key is missing or wrong. The status is 401, but the caller has done nothing wrong.
  jwtsigningfailed: 'upstream_error',
  insufficientkeylength: 'upstream_error',

  // The key or token is good, but no API product of the app covers this operation. Apigee answers 401.
  invalidapicallasnoapiproductmatchfound: 'not_allowed_for_product',
  apiproductdoesnotexist: 'not_allowed_for_product',
  apiresourcedoesnotexist: 'not_allowed_for_product',
  invalidapikeyforgivenresource: 'not_allowed_for_product',
  invalidclientidforgivenresource: 'not_allowed_for_product',
  consumerkeymissingapiproductassociation: 'not_allowed_for_product',

  // VerifyAPIKey, and the state of the app or developer for both kinds of check
  failedtoresolveapikey: 'invalid_api_key',
  invalidapikey: 'invalid_api_key',
  apikeynotapproved: 'invalid_api_key',
  invalidconsumerkey: AUTH,
  consumerkeyexpired: AUTH,
  appnotapproved: AUTH,
  invalidclientappnotapproved: AUTH,
  invalidclientclientidnotapproved: AUTH,
  developerstatusnotactive: AUTH,
  companystatusnotactive: AUTH,

  // The connection to the backend, and Apigee's own time limits
  serviceunavailable: 'upstream_unavailable',
  noactivetargets: 'upstream_unavailable',
  sslhandshakefailed: 'upstream_unavailable',
  noresolvedhost: 'upstream_unavailable',
  proxytunnelcreationfailed: 'upstream_unavailable',
  gatewaytimeout: 'upstream_timeout',
  apitimedout: 'upstream_timeout',
  unexpectedeofattarget: 'upstream_error',
  badgateway: 'upstream_error',
  requesttimeout: 'invalid_request' // the client did not finish sending its request
};

// A fault that is not in the list, by the status Apigee gave it. Everything else is upstream_error.
var BY_STATUS = {
  400: 'invalid_request', 401: AUTH, 403: 'not_allowed_for_product', 404: 'not_found', 405: 'method_not_allowed',
  408: 'invalid_request', 411: 'invalid_request', 413: 'invalid_request', 414: 'invalid_request', 415: 'invalid_request',
  422: 'invalid_request', 429: 'rate_limited', 431: 'invalid_request', 503: 'upstream_unavailable', 504: 'upstream_timeout'
};

// An error status sent by the backend. Its 401 or 404 is about our request to it, not about the client's request to us.
var BY_BACKEND_STATUS = {
  400: 'invalid_request', 413: 'invalid_request', 422: 'invalid_request', 429: 'upstream_unavailable', 503: 'upstream_unavailable',
  504: 'upstream_timeout'
};

// The "error" of RFC 6749 section 5.2, for a proxy that sets gateway.error.shape to "oauth". The codes above stay as they are for the
// status, the headers and the log; this is only another way to write them down.
function oauthError(code, status, fault) {
  if (status === 401) return 'invalid_client';
  if (status === 429 || status === 503) return 'temporarily_unavailable';
  if (status >= 500) return 'server_error';
  if (fault === 'unsupportedgranttype') return 'unsupported_grant_type';
  if (fault === 'invalidscope') return 'invalid_scope';
  return 'invalid_request';
}

function get(name) {
  var value = context.getVariable(name);
  return value === null || value === undefined ? '' : String(value);
}

function set(name, value) {
  context.setVariable(name, String(value));
}

// Seconds until a quota policy starts counting again.
function untilReset(policy, otherwise, now) {
  var seconds = Math.ceil((Number(get('ratelimit.' + policy + '.expiry.time')) - now) / 1000);
  return seconds >= 1 && seconds <= 31 * 86400 ? seconds : otherwise;
}

function retryAfter(code, now) {
  var asked = Number(get('gateway.error.retry_after'));
  if (asked >= 1) return Math.ceil(asked);
  if (code === 'request_quota_exceeded') return untilReset(get('request_quota_policy') || 'Q-Requests', 60, now);
  if (code === 'token_quota_exceeded') {
    var midnight = 86400 - Math.floor(now / 1000) % 86400; // a daily budget starts again at midnight UTC
    return untilReset(get('token_quota_policy') || 'LTQ-Enforce', midnight, now);
  }
  return 1; // spike arrest looks at the last second
}

// OASValidation says what is wrong, but mixed with policy and file names and the client's own data. Only the places in the body
// are taken over, and only if they look like names of our own schema.
function placesIn(reason) {
  var found = [], pattern = /\[Path '((?:\/[A-Za-z0-9_]{1,40}){1,5})'\]/g, match;
  while (found.length < 5 && (match = pattern.exec(reason))) {
    if (found.indexOf(match[1]) < 0) found.push(match[1]);
  }
  return found;
}

function classify(fault, status, kind) {
  if (fault === 'errorresponsecode') return BY_BACKEND_STATUS[status] || 'upstream_error';
  var code = FAULTS[fault] || BY_STATUS[status] || 'upstream_error';
  return code === AUTH ? AUTH_CODES[kind] || 'invalid_token' : code;
}

(function () {
  var fault = get('fault.name').toLowerCase().replace(/^.*\./, '').replace(/[^a-z0-9]/g, '');
  var status = get('error.status.code');
  var kind = get('auth_kind');
  var own = get('gateway.error.code');
  var code = own ? (CODES.hasOwnProperty(own) ? own : 'upstream_error') : classify(fault, status, kind);
  var message = get('gateway.error.message');

  if (!message) {
    message = CODES[code][1];
    var places = code === 'invalid_request' ? placesIn(get('fault.reason')) : [];
    if (places.length) message += ' Look at: ' + places.join(', ') + '.';
  }
  set('gateway.error.code', code);
  set('gateway.error.status', CODES[code][0]);
  set('gateway.error.message', message);
  if (!get('gateway.error.fault')) set('gateway.error.fault', get('fault.name') || 'unknown');
  if (fault === 'errorresponsecode') set('gateway.error.backend_status', status);
  if (CODES[code][0] === 429) set('gateway.error.retry_after', retryAfter(code, Date.now()));

  var oauth = get('gateway.error.shape') === 'oauth';
  if (oauth) {
    if (!get('gateway.error.oauth_error')) set('gateway.error.oauth_error', oauthError(code, CODES[code][0], fault));
    set('gateway.error.message', message.replace(/[^\x20-\x21\x23-\x5b\x5d-\x7e]/g, ' ')); // what error_description may contain
  }

  if (!get('gateway.error.www_authenticate')) {
    if (code === 'invalid_client' || (oauth && CODES[code][0] === 401)) {
      set('gateway.error.www_authenticate', 'Basic realm="token"');
    } else if (code === 'invalid_token' || code === 'insufficient_scope') {
      set('gateway.error.www_authenticate', 'Bearer error="' + code + '"');
    } else if (code === 'invalid_api_key') {
      set('gateway.error.www_authenticate', 'Bearer');
    }
  }
})();
