"""
Compile and submit the Sortinghat NBO pipeline to Vertex AI.

Usage:
  # Compile only (produces nbo_pipeline.yaml):
  python scripts/run_pipeline.py --compile-only

  # Compile and submit a one-off run now:
  python scripts/run_pipeline.py --run-now

  # Compile and create a recurring daily schedule:
  python scripts/run_pipeline.py --schedule

  # Override specific parameters:
  python scripts/run_pipeline.py --run-now --num-clusters 10 --lookback-days 90
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make repo root importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from kfp import compiler
from google.cloud import aiplatform

from pipelines.nbo_pipeline import nbo_pipeline
from src.config import get_settings, load_yaml_config

PIPELINE_YAML = Path(__file__).parent.parent / "nbo_pipeline.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sortinghat NBO pipeline runner")
    parser.add_argument("--compile-only", action="store_true",
                        help="Compile pipeline to YAML, do not submit")
    parser.add_argument("--run-now", action="store_true",
                        help="Submit a one-off pipeline run immediately")
    parser.add_argument("--schedule", action="store_true",
                        help="Create/update recurring pipeline schedule")
    # Parameter overrides
    parser.add_argument("--num-clusters",   type=int,   default=None)
    parser.add_argument("--num-factors",    type=int,   default=None)
    parser.add_argument("--lookback-days",  type=int,   default=None)
    parser.add_argument("--l2-reg",         type=float, default=None)
    return parser.parse_args()


def compile_pipeline() -> Path:
    print(f"Compiling pipeline → {PIPELINE_YAML}")
    compiler.Compiler().compile(nbo_pipeline, str(PIPELINE_YAML))
    print("Compilation complete.")
    return PIPELINE_YAML


def build_parameter_values(cfg: dict, args: argparse.Namespace) -> dict:
    settings = get_settings()
    mf_cfg = cfg["models"]["matrix_factorization"]
    cl_cfg = cfg["models"]["offer_clustering"]
    dr_cfg = cfg["models"]["default_ranking"]
    ia_cfg = cfg["interaction"]

    params = {
        "project_id":           settings.gcp_project_id,
        "dataset":              settings.gcp_bq_dataset,
        "bq_location":          settings.gcp_bq_location,
        "talone_base_url":      settings.talone_base_url,
        "talone_api_key":       settings.talone_api_key,
        "talone_app_id":        settings.talone_app_id,
        "lookback_days":        ia_cfg["lookback_days"],
        "redemption_weight":    ia_cfg["redemption_weight"],
        "cart_weight":          ia_cfg["cart_weight"],
        "clustering_model_id":  cl_cfg["model_id"],
        "num_clusters":         cl_cfg["num_clusters"],
        "max_cluster_iterations": cl_cfg["max_iterations"],
        "early_stop":           cl_cfg["early_stop"],
        "popularity_weight":    dr_cfg["popularity_weight"],
        "discount_weight":      dr_cfg["discount_weight"],
        "urgency_weight":       dr_cfg["urgency_weight"],
        "mf_model_id":          mf_cfg["model_id"],
        "num_factors":          mf_cfg["num_factors"],
        "num_iterations":       mf_cfg["num_iterations"],
        "l2_reg":               mf_cfg["l2_reg"],
        "wals_alpha":           mf_cfg["wals_alpha"],
        "min_map_threshold":    mf_cfg["min_map_threshold"],
    }

    # Apply CLI overrides
    if args.num_clusters  is not None: params["num_clusters"]  = args.num_clusters
    if args.num_factors   is not None: params["num_factors"]   = args.num_factors
    if args.lookback_days is not None: params["lookback_days"] = args.lookback_days
    if args.l2_reg        is not None: params["l2_reg"]        = args.l2_reg

    return params


def submit_run(pipeline_yaml: Path, cfg: dict, args: argparse.Namespace) -> None:
    settings = get_settings()
    aiplatform.init(
        project=settings.gcp_project_id,
        location=settings.gcp_region,
        staging_bucket=settings.gcp_vertex_bucket,
    )

    params = build_parameter_values(cfg, args)
    job = aiplatform.PipelineJob(
        display_name="sortinghat-nbo",
        template_path=str(pipeline_yaml),
        parameter_values=params,
        pipeline_root=f"{settings.gcp_vertex_bucket}/pipeline_root",
    )
    print("Submitting pipeline run…")
    job.submit(service_account=cfg["pipeline"]["service_account"])
    print(f"Pipeline submitted: {job.resource_name}")


def create_schedule(pipeline_yaml: Path, cfg: dict, args: argparse.Namespace) -> None:
    settings = get_settings()
    aiplatform.init(
        project=settings.gcp_project_id,
        location=settings.gcp_region,
        staging_bucket=settings.gcp_vertex_bucket,
    )

    params = build_parameter_values(cfg, args)
    schedule = aiplatform.PipelineJobSchedule(
        pipeline_spec_uri=str(pipeline_yaml),
        display_name="sortinghat-nbo-daily",
        pipeline_root=f"{settings.gcp_vertex_bucket}/pipeline_root",
    )
    schedule.create(
        cron=cfg["pipeline"]["schedule_cron"],
        max_concurrent_run_count=1,
        max_run_count=None,
        service_account=cfg["pipeline"]["service_account"],
        parameter_values=params,
    )
    print(f"Schedule created: {schedule.resource_name}")


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config()

    pipeline_yaml = compile_pipeline()

    if args.compile_only:
        return

    if args.run_now:
        submit_run(pipeline_yaml, cfg, args)

    if args.schedule:
        create_schedule(pipeline_yaml, cfg, args)

    if not args.run_now and not args.schedule:
        print("Nothing submitted. Use --run-now or --schedule to execute.")


if __name__ == "__main__":
    main()
