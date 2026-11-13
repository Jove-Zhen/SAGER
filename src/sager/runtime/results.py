"""Publish completed metrics and run artifacts."""
import csv
import shutil

from .workspace import write_json


def save_results(workspace, config, metrics, llm):
    write_json(workspace.root / "metrics.json", metrics)
    write_json(workspace.root / "usage.json", {
        "model": getattr(llm, "model", "injected-test-client"),
        "requests": getattr(llm, "total_requests", 0),
        "input_tokens": getattr(llm, "total_input_tokens", 0),
        "output_tokens": getattr(llm, "total_output_tokens", 0),
    })
    with (workspace.root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        row = {"implementation": "sager-community", "dataset": config["dataset"]["name"],
               "n_eval_users": config["eval"]["n_eval_users"], **metrics}
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    shutil.copytree(workspace.skills, workspace.root / "skills_final")
