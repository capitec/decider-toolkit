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
<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 0 550 230" role="img" aria-label="import decikit: model development flows into the production pipeline">
<defs>
<linearGradient id="mm-grad" gradientUnits="userSpaceOnUse" x1="0" y1="45" x2="0" y2="185">
<stop offset="0" stop-color="#6FA8F0"/>
<stop offset="1" stop-color="#F08A92"/>
</linearGradient>
<!-- the typing effect: the clip grows one character at a time -->
<clipPath id="mm-type"><rect x="14" y="100" width="0" height="30">
<animate attributeName="width" values="0;8;16;24;32;40;48;56;64;72;80;88;96;104;112" keyTimes="0.0000;0.0714;0.1429;0.2143;0.2857;0.3571;0.4286;0.5000;0.5714;0.6429;0.7143;0.7857;0.8571;0.9286;1.0000" calcMode="discrete" begin="0.15s" dur="0.49s" fill="freeze"/>
</rect></clipPath>
</defs>
<g class="mm-in" style="animation-delay:0s"><rect x="0" y="98" width="150" height="34" rx="6" fill="currentColor" fill-opacity="0.06" stroke="currentColor" stroke-opacity="0.7" stroke-width="1.5"/></g>
<text clip-path="url(#mm-type)" x="14" y="120" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="13" font-weight="600" textLength="112" lengthAdjust="spacingAndGlyphs"><tspan fill="#A77BE0">import</tspan><tspan fill="currentColor"> decikit</tspan></text>
<rect class="mm-cursor" x="14" y="106" width="1.6" height="17" fill="currentColor">
<animate attributeName="x" values="14;22;30;38;46;54;62;70;78;86;94;102;110;118;126" keyTimes="0.0000;0.0714;0.1429;0.2143;0.2857;0.3571;0.4286;0.5000;0.5714;0.6429;0.7143;0.7857;0.8571;0.9286;1.0000" calcMode="discrete" begin="0.15s" dur="0.49s" fill="freeze"/>
<animate attributeName="opacity" values="1;0" begin="0.64s" dur="0.2s" fill="freeze"/>
</rect>
<path class="mm-draw" style="animation-delay:0.62s;animation-duration:0.35s;animation-timing-function:cubic-bezier(0.25,0.6,0.35,1)" d="M 150 115 C 182 115, 182 45, 215 45" pathLength="1" fill="none" stroke="#6FA8F0" stroke-opacity="0.6" stroke-width="1.2"/>
<path class="mm-draw" style="animation-delay:0.62s;animation-duration:0.35s;animation-timing-function:cubic-bezier(0.25,0.6,0.35,1)" d="M 150 115 C 182 115, 182 185, 215 185" pathLength="1" fill="none" stroke="#F08A92" stroke-opacity="0.6" stroke-width="1.2"/>
<g class="mm-in" style="animation-delay:0.82s;animation-duration:0.35s;animation-timing-function:cubic-bezier(0.25,0.6,0.35,1)"><rect x="215" y="22" width="150" height="46" rx="6" fill="none" stroke="#6FA8F0" stroke-opacity="0.85" stroke-width="1.5"/><text x="290" y="42" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#6FA8F0" letter-spacing="1.5">MODEL</text><text x="290" y="56" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#6FA8F0" letter-spacing="1.5">DEVELOPMENT</text></g>
<g class="mm-in" style="animation-delay:0.82s;animation-duration:0.35s;animation-timing-function:cubic-bezier(0.25,0.6,0.35,1)"><rect x="215" y="162" width="150" height="46" rx="6" fill="none" stroke="#F08A92" stroke-opacity="0.85" stroke-width="1.5"/><text x="290" y="182" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#F08A92" letter-spacing="1.5">PRODUCTION</text><text x="290" y="196" text-anchor="middle" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="10" font-weight="700" fill="#F08A92" letter-spacing="1.5">PIPELINE</text></g>
<path class="mm-draw" style="animation-delay:1.0s;animation-duration:0.6s;animation-timing-function:cubic-bezier(0.25,0.6,0.35,1)" d="M 367 45 C 445 45, 445 185, 387 185" pathLength="1" fill="none" stroke="url(#mm-grad)" stroke-width="2.5" stroke-linecap="round"/>
<polygon class="mm-head" style="animation-delay:1.5s;animation-duration:0.25s" points="387,177 387,193 369,185" fill="#F08A92"/>
<g class="mm-head" style="animation-delay:1.5s;animation-duration:0.25s" font-family="SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace" font-size="13" fill="currentColor" fill-opacity="0.6"><text x="438" y="109"># same model,</text><text x="438" y="127"># no handover</text></g>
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
