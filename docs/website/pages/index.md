---
icon: lucide/house
---

<style>.center-content a { text-decoration: none; }</style>

<div class="center-content" markdown="1">

<div class="hero" markdown="1" style="margin-bottom:1.5rem">

<img class="hero-logo logo-light" src="../assets/decider-toolkit-logo.svg" alt="Decider Toolkit">
<img class="hero-logo logo-dark" src="../assets/decider-toolkit-logo-dark.svg" alt="">

# Decider Toolkit { .sr-only }

</div>

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![Polars](https://img.shields.io/badge/Polars-DataFrame-blue.svg)](https://pola.rs/)
[![Pandas](https://img.shields.io/badge/Pandas-DataFrame-green.svg)](https://pandas.pydata.org/)
[![PySpark](https://img.shields.io/badge/PySpark-DataFrame-orange.svg)](https://spark.apache.org/docs/latest/api/python/)

<div style="margin-top:1.5rem"></div>

A Python toolkit for building models and running the decisions that use them in production.
Profile, bin and score on the development side, then assemble plain Python functions into decision pipelines that run in batch or on a single record, with no handover document in between.

<div class="mindmap">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 0 510 230" role="img" aria-label="Decider Toolkit: model development flows into the production pipeline">
<defs>
<linearGradient id="mm-grad" gradientUnits="userSpaceOnUse" x1="0" y1="45" x2="0" y2="185">
<stop offset="0" stop-color="#6FA8F0"/>
<stop offset="1" stop-color="#F08A92"/>
</linearGradient>
</defs>
<g class="mm-in" style="animation-delay:0.00s"><rect x="25" y="98.0" width="100" height="34" rx="6" fill="none" stroke="currentColor" stroke-opacity="0.7" stroke-width="1.5"/><text x="75.0" y="120" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="14" font-weight="600" fill="currentColor" letter-spacing="1">decikit</text></g>
<g class="mm-in" style="animation-delay:0.15s"><path d="M 125 115 C 170 115, 170 45, 215 45" fill="none" stroke="#6FA8F0" stroke-opacity="0.5" stroke-width="1.2"/></g>
<g class="mm-in" style="animation-delay:0.25s"><rect x="215" y="22.0" width="150" height="46" rx="6" fill="none" stroke="#6FA8F0" stroke-opacity="0.85" stroke-width="1.5"/><text x="290.0" y="42" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#6FA8F0" letter-spacing="1.5">MODEL</text><text x="290.0" y="56" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#6FA8F0" letter-spacing="1.5">DEVELOPMENT</text></g>
<g class="mm-in" style="animation-delay:0.30s"><path d="M 125 115 C 170 115, 170 185, 215 185" fill="none" stroke="#F08A92" stroke-opacity="0.5" stroke-width="1.2"/></g>
<g class="mm-in" style="animation-delay:0.40s"><rect x="215" y="162.0" width="150" height="46" rx="6" fill="none" stroke="#F08A92" stroke-opacity="0.85" stroke-width="1.5"/><text x="290.0" y="182" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#F08A92" letter-spacing="1.5">PRODUCTION</text><text x="290.0" y="196" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#F08A92" letter-spacing="1.5">PIPELINE</text></g>
<path class="mm-draw" d="M 367 45 C 475 45, 475 185, 387 185" pathLength="1" fill="none" stroke="url(#mm-grad)" stroke-width="2.5" stroke-linecap="round"/>
<polygon class="mm-head" points="387,177 387,193 369,185" fill="#F08A92"/>
</svg>
</div>

</div>

<!-- <div class="grid cards" markdown>

- [Installation](getting-started.md)

    Install the decider toolkit, run a pipeline over a frame, score one record and retune a param.

- [Overview](overview/index.md)

    Steps, params, the three run modes and the words the rest of the docs use.

- [User guides](guides/pipeline/steps-and-params.md)

    Steps and params, branches and loops, money and nested types, trees, tables, scorecards, projects, serving, debugging, checks and experiments.

- [Tutorials](tutorials/quickstart.md)

    Worked projects: loan granting and pricing, and comparing two policy versions.

- [Architecture](architecture/index.md)

    The design from the high-level picture down to every component of the engine, the lab and the tooling.

- [API reference](api-reference/index.md)

    The public API, generated from the docstrings.

</div> -->
