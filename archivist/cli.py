"""Initial command-line front end."""

import typer

app = typer.Typer(help="Local notes assistant.")


@app.callback()
def main() -> None:
    """Run Archivist commands."""


if __name__ == "__main__":
    app()
