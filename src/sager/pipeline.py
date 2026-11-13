"""Load inputs, initialize skills, warm up, and evaluate in a fresh workspace."""

from pathlib import Path
import shutil

from sager.llm.factory import create_client
from sager.llm.audit import ObservedClient
from sager.runtime.logging import run_logging
from sager.runtime.environment import runtime_environment
from sager.runtime.workspace import RunWorkspace
from sager.runtime.results import save_results


def prepare_inputs(config, output_root="runs", run_id=None):
    """No LLM is created here. Validate data and the exact cohort before any API call."""
    from sager.data.processed import create_dataset
    from sager.evaluation.cohort import select_eval_users
    from sager.evaluation.candidates import ensure_candidate_capacity, validate_candidate_file

    dataset = create_dataset(config["dataset"])
    user_ids = select_eval_users(dataset, config, split="test",
                                 n_eval_users=config["eval"].get("n_eval_users"),
                                 seed=config["dataset"]["seed"])
    if not user_ids:
        raise ValueError("No eligible evaluation users")
    if config["eval"].get("fixed_candidates"):
        validate_candidate_file(dataset, config["eval"]["fixed_candidates"], user_ids,
                                config["eval"]["candidate_size"])
    else:
        ensure_candidate_capacity(dataset, user_ids, config["eval"]["candidate_size"])
    if config["warmup"]["enabled"] and config["warmup"]["rounds"] > 0:
        ensure_candidate_capacity(dataset, user_ids, config["eval"]["candidate_size"], "valid")
    workspace = RunWorkspace.create(output_root, config["dataset"]["name"], run_id)
    directory = Path(config["dataset"]["data_dir"])
    name = config["dataset"]["name"]
    inputs = [directory / f"{name}{ext}" for ext in (".inter", ".meta", ".instruction")]
    inputs.extend(Path(config["eval"][key]) for key in ("eval_user_list", "fixed_candidates")
                  if config["eval"].get(key))
    # Reuse this ordered cohort in every stage.
    config["eval"]["eval_user_list"] = str(workspace.root / "inputs" / "eval_users.json")
    config["eval"]["n_eval_users"] = len(user_ids)
    if config["eval"].get("fixed_candidates"):
        target = workspace.root / "inputs" / "fixed_candidates.json"
        shutil.copy2(config["eval"]["fixed_candidates"], target)
        config["eval"]["fixed_candidates"] = str(target)
    workspace.record(config, inputs, user_ids, dataset=dataset)
    workspace.status("prepared", n_users=len(user_ids), api_calls=0)
    return dataset, workspace


def execute(config, dataset, workspace, client=None, debug_prompts=False, debug_users=10):
    """Run recommendation evaluation in an isolated workspace."""
    workspace.claim(config, dataset)
    from sager.recommendation.engine import RecommendationEngine
    from sager.skills.library import SkillLibrary
    from sager.evaluation.runner import EvaluationRunner

    features = config["features"]
    with runtime_environment(features, workspace.traces,
                             workspace.root / "debug_prompts" if debug_prompts else None,
                             debug_users, config["eval"].get("fixed_candidates")), run_logging(workspace):
        try:
            workspace.status("running", n_users=config["eval"]["n_eval_users"])
            llm = ObservedClient(client if client is not None else create_client(config["llm"]),
                                 workspace.root / "llm_events.jsonl")
            skills = SkillLibrary(str(workspace.skills), str(workspace.user_skills),
                                      dataset_name=config["dataset"]["name"])
            engine = RecommendationEngine.from_config(dataset, llm, skills, config)
            evaluator = EvaluationRunner(engine, dataset, config["evolution"])
            evaluator.config = config
            evaluator.run_dir = workspace.root
            metrics = evaluator.run(
                split="test", eval_feedback=config["train"]["eval_feedback"],
                n_eval_users=config["eval"]["n_eval_users"],
                n_eval_candidates=config["eval"]["candidate_size"], seed=config["dataset"]["seed"],
                parallel_workers=config["train"]["parallel_workers"],
                warmup_parallel_workers=config["train"]["warmup_parallel_workers"],
                warmup_config=config["warmup"],
            )
            if llm.failed_calls or engine.ranker.failed_rankings:
                raise RuntimeError("LLM calls failed; partial traces retained, metrics not published")
            save_results(workspace, config, metrics, llm)
            workspace.status("complete", metrics=metrics)
            print(f"Results saved to {workspace.root}")
            return metrics
        except BaseException as exc:
            # Persist exception types without request details.
            workspace.status("failed", error_type=type(exc).__name__)
            raise
