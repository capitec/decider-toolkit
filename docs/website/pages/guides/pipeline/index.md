---
icon: lucide/workflow
---

# Production Pipeline

This guide covers building a decision pipeline as code, running it as a service, proving it behaves and extending it. You write steps as plain Python functions, put the policy in versioned parameters and config documents, and serve the result over HTTP. If you are still fitting or tuning the model itself, start with [model development](../model-development/index.md).

Read the stages in order the first time. Later, jump to the page you need.

## Build

Write the steps and the policy.

- [Steps and params](steps-and-params.md): read first, for functions, `param` and `flow`.
- [Branches, loops and frames](branches-loops-frames.md): when a decision forks, repeats or needs a whole frame.
- [Types and money](types-and-money.md): when you handle `Decimal`, `Currency`, text or nested data.
- [Trees, tables and scorecards](trees-tables-scorecards.md): when the policy lives in a document, not code.
- [Parameter tables](parameter-tables.md): when params vary by segment.
- [Flow files](flow-files.md): when a pipeline is written in YAML.

## Run

Ship it.

- [Projects and serving](projects-and-serving.md): when you are ready to serve a pipeline and retune it by config version.
- [Compile and fallback](compile-and-fallback.md): when you ask why a step is slow or what the modes do.
- [CLI and MCP](cli-and-mcp.md): when you want the command list or to connect an agent.

## Verify

Show that it is right.

- [Debugging and testing](debugging-and-testing.md): when a result looks wrong, or before you merge.
- [Tracing](tracing.md): when you need decision evidence for an audit.
- [Checks](checks.md): when you want rules enforced in CI.
- [Diff and equivalence](diff-and-equivalence.md): when you compare two revisions or two engines.
- [Experiments](experiments.md): when you test a policy change over a population.
- [Data and datasets](data-and-datasets.md): when you name and load the data these tools run on.

## Extend

- [Extending](extending.md): when you need a step type, check, dataset or store of your own.

## Walkthroughs

- [Loan granting and pricing](walkthroughs/loan-granting-and-pricing.md): a project built, served and retuned end to end.
- [Compare two policy versions](walkthroughs/compare-two-policy-versions.md): measure what a policy change does to decisions.
