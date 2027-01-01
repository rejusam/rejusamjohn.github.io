// Runs at the site's earlier address, where this page is the only one that does
// not redirect. Saved lesson progress goes to reju.nz in the URL fragment, which
// browsers never send to a server.
(function () {
  var saved = null;
  try {
    saved = localStorage.getItem('rsj-ml:v1');
  } catch (e) {
    // Storage is blocked: there is nothing to bring over.
  }
  location.replace('https://reju.nz/ml/#progress=' + encodeURIComponent(saved || ''));
})();
