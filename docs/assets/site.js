// Optional comfort only: every link and menu works without this file.
(function () {
  var menus = document.querySelectorAll('.menu');
  function closeAll(except) {
    menus.forEach(function (m) { if (m !== except) m.open = false; });
  }
  menus.forEach(function (m) {
    m.addEventListener('toggle', function () { if (m.open) closeAll(m); });
    m.addEventListener('click', function (e) { if (e.target.closest('a')) m.open = false; });
  });
  document.addEventListener('click', function (e) { if (!e.target.closest('.menu')) closeAll(); });
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape') return;
    var open = document.querySelector('.menu[open]');
    if (open) { open.open = false; open.querySelector('summary').focus(); }
  });
  // Opened straight from disk, folder links would show a file listing.
  if (location.protocol === 'file:') {
    document.querySelectorAll('a[href$="/"]:not([href^="http"])').forEach(function (a) {
      a.setAttribute('href', a.getAttribute('href') + 'index.html');
    });
  }
})();
