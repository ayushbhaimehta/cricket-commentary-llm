// Sets gateway.request.too_large. The body itself is measured, not Content-Length: a chunked request has no such header.
(function () {
  var max = Number(properties.maxBytes);
  var body = String(context.getVariable('request.content') || '');
  var bytes = body.length;
  for (var i = 0; i < body.length && bytes <= max; i++) {
    var c = body.charCodeAt(i);
    if (c > 0x7ff && (c < 0xd800 || c > 0xdfff)) bytes += 2; // 3 bytes in UTF-8
    else if (c > 0x7f) bytes += 1; // 2 bytes, or half of a 4 byte character
  }
  context.setVariable('gateway.request.too_large', String(bytes > max));
})();
