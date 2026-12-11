// Rewrite `.page-toc` TOC entries so each leaf renders as a Python
// import line: `from <h2-text> import <h3-text>`.
//
// Markdown usage:
//   <div class="page-toc" markdown="1">
//   [TOC]
//   </div>
//
// Runs on initial load and on every Material/Zensical instant-navigation
// page swap.

function buildTocFromHeadings(wrapper) {
    const article = wrapper.closest('.md-content__inner') ||
                    wrapper.closest('article') ||
                    document.querySelector('.md-content__inner');
    if (!article) return null;

    const headings = article.querySelectorAll('h2[id], h3[id]');
    if (headings.length === 0) return null;

    const toc = document.createElement('div');
    toc.className = 'toc';

    const topUl = document.createElement('ul');
    let currentH2Li = null;
    let currentNestedUl = null;

    headings.forEach(h => {
        const level = h.tagName === 'H2' ? 2 : 3;
        const id = h.getAttribute('id');
        const nameCode = h.querySelector('code:not(.doc-symbol)');
        const text = nameCode
            ? nameCode.textContent.trim()
            : h.textContent.replace(/[¶#]/, '').trim();
        const href = '#' + id;

        if (level === 2) {
            currentH2Li = document.createElement('li');
            const a = document.createElement('a');
            a.setAttribute('href', href);
            a.textContent = text;
            currentH2Li.appendChild(a);
            topUl.appendChild(currentH2Li);
            currentNestedUl = null;
        } else if (level === 3 && currentH2Li) {
            if (!currentNestedUl) {
                currentNestedUl = document.createElement('ul');
                currentH2Li.appendChild(currentNestedUl);
            }
            const li = document.createElement('li');
            const a = document.createElement('a');
            a.setAttribute('href', href);
            a.textContent = text;
            li.appendChild(a);
            currentNestedUl.appendChild(li);
        }
    });

    toc.appendChild(topUl);
    return toc;
}

function rewritePageToc() {
    document.querySelectorAll('.page-toc').forEach(wrapper => {
        let toc = wrapper.querySelector('.toc');

        if (!toc) {
            toc = buildTocFromHeadings(wrapper);
            if (!toc) return;
            wrapper.appendChild(toc);
        }

        // Allow pages to keep standard TOC behavior (no import-line rewrite)
        // while still using the same wrapper class for styling.
        if (wrapper.hasAttribute('data-no-rewrite')) {
            // Keep TOC visible: CSS hides .toc until this marker is set.
            toc.dataset.pageTocRewritten = '1';
            return;
        }

        if (toc.dataset.pageTocRewritten === '1') return;
        toc.dataset.pageTocRewritten = '1';

        // Optional dotted prefix supplied via `data-prefix` on the
        // wrapper, e.g. `<div class="page-toc" data-prefix="credit_crate.analytics">`.
        // When set, every top-level entry's text is prepended with
        // `<prefix>.` (unless already present).
        const prefix = (wrapper.dataset.prefix || '').replace(/\.+$/, '');

        // Optional `data-paren` attribute. When present, render the
        // import line in the multi-line parenthesised form:
        //   from <mod> import (
        //       a,
        //       b,
        //   )
        const paren = wrapper.hasAttribute('data-paren');

        // Optional `data-import-level` attribute to choose which TOC
        // heading level becomes the imported names:
        //   - "2": use top-level entries (h2-like)
        //   - "3": use nested entries under each top-level entry (h3-like)
        // Defaults to "3" for backward compatibility.
        // Legacy `data-flat` still maps to level "2".
        const importLevelAttr = (wrapper.dataset.importLevel || '').trim();
        const importLevel = importLevelAttr === '2' || importLevelAttr === '3'
            ? importLevelAttr
            : (wrapper.hasAttribute('data-flat') ? '2' : '3');

        // Helper: build the import body (everything after `import `)
        // from a list of {name, href} entries, honoring `paren`.
        function buildBody(entries) {
            const links = entries.map(({ name, href }) =>
                `<a class="tok-name" href="${escapeHtml(href)}">` +
                `${escapeHtml(name)}</a>`
            );
            if (!paren) {
                return {
                    html: links.join('<span class="tok-punct">,</span> '),
                    text: entries.map(e => e.name).join(', '),
                };
            }
            const items = links
                .map(l => `<span class="page-toc-item">${l}` +
                    '<span class="tok-punct">,</span></span>')
                .join('');
            const text = entries.map(e => `    ${e.name},`).join('\n');
            return {
                html: '<span class="tok-punct">(</span>' +
                    items +
                    '<span class="tok-punct">)</span>',
                text: `(\n${text}\n)`,
            };
        }

        // Optional `data-flat` attribute. When present, collapse the
        // top-level entries themselves into a single
        // `from <prefix> import h2_a, h2_b, ...` line and ignore any
        // deeper nesting. Useful for pages where the headings ARE the
        // names being imported (e.g. submodules of a package).
        if (importLevel === '2') {
            const tops = Array.from(
                toc.querySelectorAll(':scope > ul > li > a')
            );
            if (tops.length === 0 || !prefix) return;

            const entries = tops.map(a => {
                const t = a.textContent.trim();
                const nm = t.match(/[A-Za-z_][A-Za-z0-9_]*$/);
                return {
                    name: nm ? nm[0] : t,
                    href: a.getAttribute('href') || '',
                };
            });

            const body = buildBody(entries);
            const line =
                '<span class="tok-kw">from</span> ' +
                `<span class="tok-mod">${escapeHtml(prefix)}</span> ` +
                '<span class="tok-kw">import</span> ' +
                body.html;

            const copyText = `from ${prefix} import ${body.text}`;
            toc.innerHTML =
                `<ul><li class="page-toc-import" data-copy-text="${escapeHtml(copyText)}">` +
                `${line}</li></ul>`;
            installCopyButtons(toc);
            return;
        }

        // Each heading's anchor is its full dotted path, e.g.
        // `#decikit.analytics.profiling.describe_numeric`, so a name is
        // importable from `prefix` when its anchor is `<prefix>.<name>`.
        // Deeper anchors (class methods) are skipped, and so is the page
        // title. Any other heading (e.g. `## Steps`) starts a labelled
        // group with its own import line.
        if (!prefix) return;
        const links = Array.from(toc.querySelectorAll('a'));
        const title = toc.querySelector(':scope > ul > li > a');
        const groups = [{ label: null, entries: [] }];

        links.forEach(a => {
            if (a === title) return;
            const href = a.getAttribute('href') || '';
            const id = decodeURIComponent(href.replace(/^#/, ''));
            if (id.startsWith(prefix + '.')) {
                const name = id.slice(prefix.length + 1);
                if (!name.includes('.')) {
                    groups[groups.length - 1].entries.push({ name, href });
                }
            } else if (!id.includes('.')) {
                groups.push({ label: a.textContent.trim(), href, entries: [] });
            }
        });

        const items = groups.filter(g => g.entries.length > 0).map(g => {
            const body = buildBody(g.entries);
            const copyText = `from ${prefix} import ${body.text}`;
            const line =
                `<li class="page-toc-import" data-copy-text="${escapeHtml(copyText)}">` +
                '<span class="tok-kw">from</span> ' +
                `<span class="tok-mod">${escapeHtml(prefix)}</span> ` +
                '<span class="tok-kw">import</span> ' +
                `${body.html}</li>`;
            if (g.label === null) return line;
            return `<li><a href="${escapeHtml(g.href)}">` +
                `<span class="tok-mod">${escapeHtml(g.label)}</span></a>` +
                `<ul>${line}</ul></li>`;
        });

        if (items.length === 0) {
            wrapper.hidden = true;
            return;
        }
        toc.innerHTML = `<ul>${items.join('')}</ul>`;
        installCopyButtons(toc);
    });
}

function installCopyButtons(toc) {
    toc.querySelectorAll('.page-toc-import').forEach(line => {
        if (line.querySelector('.page-toc-copy')) return;

        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'page-toc-copy md-code__button';
        button.setAttribute('data-md-type', 'copy');
        button.setAttribute('aria-label', 'Copy to clipboard');
        button.setAttribute('title', 'Copy to clipboard');

        button.addEventListener('click', async event => {
            event.preventDefault();
            event.stopPropagation();

            const copyText = line.dataset.copyText || line.innerText.trim();
            const ok = await copyToClipboard(copyText);
            if (!ok) return;

            button.classList.add('is-copied');
            button.setAttribute('data-md-state', 'done');
            button.setAttribute('aria-label', 'Copied to clipboard');
            button.setAttribute('title', 'Copied to clipboard');
            window.setTimeout(() => {
                button.classList.remove('is-copied');
                button.removeAttribute('data-md-state');
                button.setAttribute('aria-label', 'Copy to clipboard');
                button.setAttribute('title', 'Copy to clipboard');
            }, 1200);
        });

        line.appendChild(button);
    });
}

async function copyToClipboard(text) {
    if (!text) return false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
        try {
            await navigator.clipboard.writeText(text);
            return true;
        } catch {
            // Fall through to legacy copy.
        }
    }

    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'absolute';
    textarea.style.left = '-9999px';
    document.body.appendChild(textarea);
    textarea.select();

    let copied = false;
    try {
        copied = document.execCommand('copy');
    } finally {
        document.body.removeChild(textarea);
    }
    return copied;
}

function escapeHtml(s) {
    return s
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
}

if (typeof window !== 'undefined' && window.document$ &&
    typeof window.document$.subscribe === 'function') {
    window.document$.subscribe(() => rewritePageToc());
} else {
    document.addEventListener('DOMContentLoaded', rewritePageToc);
}
