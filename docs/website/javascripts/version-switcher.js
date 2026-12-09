// Adds a version dropdown to the header. CI writes /versions.json (strings,
// "latest" first), puts each release at /<version>/ and the newest build at the
// site root too. One build serves both places, so the location decides which.
(function () {
  const scope = window.__md_scope; // root of this build: /<site>/ or /<site>/<version>/
  const load = (url) => fetch(url).then((r) => (r.ok ? r.json() : Promise.reject()));

  function inject(versions, base, current) {
    const title = document.querySelector('.md-header__title');
    if (!title) return;

    const select = document.createElement('select');
    select.className = 'version-switcher';
    select.title = 'Switch version';
    select.setAttribute('aria-label', 'Documentation version');
    versions.forEach((v) => {
      const href = new URL(v === 'latest' ? '.' : v + '/', base).href;
      const option = new Option(v === 'latest' || v === 'dev' ? v : 'v' + v, href);
      option.selected = v === current;
      select.add(option);
    });
    select.addEventListener('change', () => { window.location.href = select.value; });

    // In the header, between the title and the palette toggle, so it is in the same place on every page.
    title.after(select);
  }

  // The root copy has versions.json beside it; a versioned copy has it one level up.
  load(new URL('versions.json', scope))
    .then((versions) => [versions, scope, 'latest'])
    .catch(() =>
      load(new URL('../versions.json', scope)).then((versions) => [
        versions,
        new URL('..', scope),
        scope.pathname.split('/').filter(Boolean).pop(),
      ])
    )
    .then(([versions, base, current]) => inject(versions, base, current))
    .catch(() => {}); // no versions.json (local preview): no dropdown
})();
