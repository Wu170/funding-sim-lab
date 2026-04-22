import json

import typer

from funding_sim_lab.pipelines.rollout import run_demo_rollout


app = typer.Typer(help="Funding simulation lab CLI")


@app.callback()
def main() -> None:
    """Funding simulation lab CLI."""
    return None


@app.command()
def demo() -> None:
    """Run a tiny demo rollout."""
    result = run_demo_rollout()
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
