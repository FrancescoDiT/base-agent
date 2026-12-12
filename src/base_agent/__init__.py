def main() -> None:
    """Console-script target (base-agent = "base_agent:main"). The import is deferred so that
    importing a subpackage such as base_agent.bus does not load the whole application."""
    from base_agent.app import cli

    cli()
