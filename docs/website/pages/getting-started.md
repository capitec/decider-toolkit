---
icon: lucide/package-open
---

# Installation

The toolkit is published to PyPI and needs Python 3.12 or newer, as older environments will fail to install it. The base package has the fewest dependencies, so it installs quickly and there is less that can break. Pick the command below that matches how you work.

=== "latest"

    ```bash
    pip install decikit
    ```

    optional extras:

    ```py
    pip install "decikit[serve-starlette,yaml]"
    ```

    ??? info "All available extras"
        The base install covers building models and running pipelines. Add an extra only when you need it, and combine several with a comma:

        | Extra | Adds |
        |---|---|
        | `notebook` | IPython helpers for notebooks |
        | `serve-starlette` | Serve a pipeline over HTTP with `decikit serve` |
        | `yaml` | Flow files written in YAML |
        | `experiments` | Experiment plots and reports |
        | `mcp` | `decikit mcp`, the MCP server for agents |
        | `all` | Everything above, and more |

=== "version"

    ```bash
    pip install "decikit==X.Y.Z"
    ```

=== "uv"

    ```bash
    uv add decikit
    ```





!!! tip "Choosing between stable and pre-release"
    Use the stable release for production and reproducible work. Every merge to the `dev` branch publishes a pre-release such as `0.3.1.dev2`, which pip skips unless you ask for it with `pip install --pre decikit`. Pre-releases are useful for trying new features early, but their behaviour can change between builds.

!!! danger "PIN YOUR VERSION IN PROD"
    Always install a specific version (for example `decikit==X.Y.Z`) rather than `latest` or a pre-release in production. This keeps your results consistent and prevents unexpected behaviour when the package is updated.

## Next

Continue to the [Overview](overview/index.md) to see how Model Development and the Production Pipeline fit together.
