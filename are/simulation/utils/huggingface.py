# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.


import logging

from datasets import IterableDataset, load_dataset

logger = logging.getLogger(__name__)


def get_huggingface_dataset_configs(dataset_name: str) -> list[str] | None:
    """
    List available configs in a Huggingface dataset.

    Args:
        dataset_name: The name of the Huggingface dataset

    Returns:
        A list of config names
    """
    import os
    from pathlib import Path

    try:
        # Check if we're in offline mode
        offline_mode = os.environ.get("HF_DATASETS_OFFLINE") == "1" or os.environ.get(
            "HF_HUB_OFFLINE"
        ) == "1"

        if offline_mode:
            # In offline mode, scan the cache directory for available configs
            cache_dir = Path.home() / ".cache" / "huggingface" / "datasets"
            # Handle dataset names with organization (e.g., "meta-agents-research-environments/gaia2")
            # HuggingFace caches datasets as "org___dataset"
            dataset_cache_name = dataset_name.replace("/", "___")
            dataset_cache_path = cache_dir / dataset_cache_name
            
            if not dataset_cache_path.exists():
                logger.warning(f"Dataset cache directory not found: {dataset_cache_path}")
                return None
            
            # Configs are direct subdirectories of the dataset cache directory
            configs = []
            for subdir in dataset_cache_path.iterdir():
                if subdir.is_dir() and not subdir.name.startswith(".") and not subdir.name.startswith("_"):
                    configs.append(subdir.name)
            
            if configs:
                configs_sorted = sorted(configs)
                logger.info(f"Found {len(configs_sorted)} cached configs for {dataset_name}: {configs_sorted}")
                return configs_sorted
            else:
                logger.warning(f"No cached configs found for {dataset_name} in {dataset_cache_path}")
                return None

        # Online mode: use the standard API
        from datasets import get_dataset_config_names

        config_names = get_dataset_config_names(dataset_name)
        return config_names
    except Exception as e:
        logger.exception(
            f"Failed to list configs from Huggingface dataset {dataset_name}",
            exc_info=e,
        )
        return None


def get_huggingface_dataset_splits(
    dataset_name: str, dataset_config: str
) -> list[str] | None:
    """
    List available splits in a Huggingface dataset config.

    Args:
        dataset_name: The name of the Huggingface dataset
        dataset_config: The config name of the Huggingface dataset

    Returns:
        A list of splits
    """
    import os
    from pathlib import Path

    try:
        # Check if we're in offline mode
        offline_mode = os.environ.get("HF_DATASETS_OFFLINE") == "1" or os.environ.get(
            "HF_HUB_OFFLINE"
        ) == "1"

        if offline_mode:
            # In offline mode, scan the cache directory for available splits
            cache_dir = Path.home() / ".cache" / "huggingface" / "datasets"
            dataset_cache_name = dataset_name.replace("/", "___")
            config_path = cache_dir / dataset_cache_name / dataset_config

            if not config_path.exists():
                logger.warning(f"Config cache directory not found: {config_path}")
                return None

            # Look for version directories
            version_dirs = [d for d in config_path.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if not version_dirs:
                logger.warning(f"No version directories found in {config_path}")
                return None

            # Use the first version directory (typically 0.0.0)
            version_dir = version_dirs[0]
            
            # Look for hash directories that contain the actual data
            hash_dirs = [d for d in version_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if not hash_dirs:
                logger.warning(f"No hash directories found in {version_dir}")
                return None

            # Look for .arrow files which contain split information
            # Format is typically: {dataset_config}-{split}.arrow or gaia2-validation.arrow
            hash_dir = hash_dirs[0]
            splits = set()
            for item in hash_dir.iterdir():
                if item.is_file() and item.name.endswith(".arrow"):
                    # Extract split name from filename
                    # Examples: "gaia2-validation.arrow" -> "validation"
                    #           "gaia2-train.arrow" -> "train"
                    filename = item.stem  # Remove .arrow extension
                    # Remove config prefix if present
                    if "-" in filename:
                        split_name = filename.split("-", 1)[1]
                        splits.add(split_name)
                    else:
                        splits.add(filename)

            if splits:
                splits_sorted = sorted(splits)
                logger.info(f"Found {len(splits_sorted)} cached splits for {dataset_name}/{dataset_config}: {splits_sorted}")
                return splits_sorted
            else:
                logger.warning(f"No arrow files found in {hash_dir}")
                return None

        # Online mode: use the standard API
        from datasets import get_dataset_split_names

        split_names = get_dataset_split_names(dataset_name, dataset_config)
        return split_names
    except Exception as e:
        logger.exception(
            f"Failed to list splits from Huggingface dataset {dataset_name}/{dataset_config}",
            exc_info=e,
        )
        return None


def list_huggingface_scenarios(
    dataset_name: str, dataset_config: str, dataset_split: str
) -> list[str] | None:
    """
    List available scenarios in a Huggingface dataset.

    Args:
        dataset_name: The name of the Huggingface dataset
        dataset_config: The config name of the Huggingface dataset
        dataset_split: The split of the Huggingface dataset

    Returns:
        A list of scenario IDs
    """
    import os
    from pathlib import Path

    try:
        logger.info(
            f"Loading scenarios from Huggingface dataset {dataset_name}/{dataset_config}/{dataset_split}"
        )

        # Check if we're in offline mode  
        offline_mode = os.environ.get("HF_DATASETS_OFFLINE") == "1" or os.environ.get(
            "HF_HUB_OFFLINE"
        ) == "1"

        if offline_mode:
            # In offline mode, use the local cache path directly
            cache_dir = Path.home() / ".cache" / "huggingface" / "datasets"
            dataset_cache_name = dataset_name.replace("/", "___")
            
            # Find the actual cache directory with version and hash
            config_path = cache_dir / dataset_cache_name / dataset_config
            if not config_path.exists():
                logger.error(f"Config cache not found: {config_path}")
                return None

            # Navigate to version/hash/split
            version_dirs = [d for d in config_path.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if not version_dirs:
                logger.error(f"No version dirs in {config_path}")
                return None

            version_dir = version_dirs[0]
            hash_dirs = [d for d in version_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if not hash_dirs:
                logger.error(f"No hash dirs in {version_dir}")
                return None

            # Build the local path for load_dataset
            cache_path = str(hash_dirs[0])
            logger.info(f"Using local cache path: {cache_path}")
            
            # Load from local cache
            ds = load_dataset(
                cache_path,
                split=dataset_split,
                streaming=True,
            )
        else:
            # Online mode
            ds = load_dataset(
                dataset_name,
                name=dataset_config,
                split=dataset_split,
                streaming=True,
                columns=["scenario_id"],
            )

        assert isinstance(ds, IterableDataset), (
            f"wrong type for the dataset {dataset_name}/{dataset_config}"
        )

        # Get all scenario IDs from the dataset
        scenario_ids = []
        for row in ds:
            scenario_id = row.get("scenario_id")
            if scenario_id:
                scenario_ids.append(scenario_id)

        return scenario_ids
    except Exception as e:
        logger.exception(
            f"Failed to list scenarios from Huggingface dataset {dataset_name}/{dataset_config}/{dataset_split}: {e}"
        )
        return None


def get_scenario_from_huggingface(
    dataset_name: str, dataset_config: str, dataset_split: str, scenario_id: str
) -> str | None:
    """
    Get a specific scenario from a Huggingface dataset.

    Args:
        dataset_name: The name of the Huggingface dataset
        dataset_config: The config name of the Huggingface dataset
        dataset_split: The split of the Huggingface dataset
        scenario_id: The ID of the scenario to retrieve

    Returns:
        The scenario data as a JSON string, or None if not found
    """
    import os
    from pathlib import Path

    try:
        logger.info(
            f"Loading scenario {scenario_id} from Huggingface dataset {dataset_name}/{dataset_config}/{dataset_split}"
        )

        # Check if we're in offline mode
        offline_mode = os.environ.get("HF_DATASETS_OFFLINE") == "1" or os.environ.get(
            "HF_HUB_OFFLINE"
        ) == "1"

        if offline_mode:
            # In offline mode, use the local cache path directly
            cache_dir = Path.home() / ".cache" / "huggingface" / "datasets"
            dataset_cache_name = dataset_name.replace("/", "___")
            
            # Find the actual cache directory with version and hash
            config_path = cache_dir / dataset_cache_name / dataset_config
            if not config_path.exists():
                logger.error(f"Config cache not found: {config_path}")
                return None

            # Navigate to version/hash
            version_dirs = [d for d in config_path.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if not version_dirs:
                logger.error(f"No version dirs in {config_path}")
                return None

            version_dir = version_dirs[0]
            hash_dirs = [d for d in version_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if not hash_dirs:
                logger.error(f"No hash dirs in {version_dir}")
                return None

            # Build the local path for load_dataset
            cache_path = str(hash_dirs[0])
            logger.info(f"Using local cache path: {cache_path}")
            
            # Load from local cache
            ds = load_dataset(
                cache_path,
                split=dataset_split,
                streaming=True
            )
        else:
            # Online mode: Load the dataset
            ds = load_dataset(
                dataset_name, name=dataset_config, split=dataset_split, streaming=True
            )

        assert isinstance(ds, IterableDataset), (
            f"Looks like the {dataset_name} is not compatible."
        )

        # Find the scenario with the given ID
        for row in ds:
            if row.get("scenario_id") == scenario_id:
                scenario_data = row.get("data")
                if scenario_data:
                    return scenario_data
                else:
                    logger.error(
                        f"Scenario {scenario_id} found but has no data in dataset {dataset_name}/{dataset_config}/{dataset_split}"
                    )
                    return None

        logger.error(
            f"Scenario {scenario_id} not found in dataset {dataset_name}/{dataset_config}/{dataset_split}"
        )
        return None

    except Exception as e:
        logger.exception(
            f"Failed to get scenario {scenario_id} from Huggingface dataset {dataset_name}/{dataset_config}/{dataset_split}: {e}"
        )
        return None


def load_scenario_from_huggingface_for_cli(
    dataset_name: str, dataset_config: str, dataset_split: str, scenario_id: str
):
    """
    Load a scenario from HuggingFace for CLI usage.

    This function provides a common interface for CLI tools to load scenarios
    from HuggingFace datasets, using the same approach as the
    huggingface_scenario_iterator but for single scenarios.

    Args:
        dataset_name: The name of the Huggingface dataset
        dataset_config: The config name of the Huggingface dataset
        dataset_split: The split of the Huggingface dataset
        scenario_id: The ID of the scenario to retrieve

    Returns:
        Tuple of (BenchmarkScenarioImportedFromJson, list[CompletedEvent])
        or (None, None) if not found
    """
    from are.simulation.benchmark.scenario_loader import load_scenario
    from are.simulation.data_handler.models import ExportedHuggingFaceMetadata

    try:
        # Get the scenario data as JSON string
        scenario_data = get_scenario_from_huggingface(
            dataset_name, dataset_config, dataset_split, scenario_id
        )

        if scenario_data is None:
            return None, None

        # Use the benchmark scenario loader to create the scenario object
        scenario, completed_events = load_scenario(
            scenario_data,
            scenario_id,
            load_completed_events=False,  # CLI doesn't need completed events
            hf_metadata=ExportedHuggingFaceMetadata(
                dataset=dataset_name,
                split=dataset_split,
                revision=None,
            ),
        )

        return scenario, completed_events

    except Exception as e:
        logger.exception(
            f"Failed to load scenario {scenario_id} from HuggingFace dataset "
            f"{dataset_name}/{dataset_config}/{dataset_split}: {e}"
        )
        return None, None


def parse_huggingface_url(url: str) -> dict[str, str] | None:
    """
    Parse a HuggingFace URL in the format: hf://datasets/dataset_name/config/split/scenario_id

    :param url: The HuggingFace URL to parse
    :return: Dictionary with parsed components or None if invalid format
    """
    if not url.startswith("hf://datasets/"):
        return None

    # Remove the hf://datasets/ prefix
    path = url[len("hf://datasets/") :]
    parts = path.split("/")

    if len(parts) < 4:
        return None

    # Extract components: dataset_name/config/split/scenario_id
    # Handle dataset names that might contain slashes (e.g., "meta-agents-research-environments/gaia2")
    if len(parts) == 4:
        dataset_name, config, split, scenario_id = parts
    elif len(parts) == 5:
        # Handle dataset names with organization (e.g., "meta-agents-research-environments/gaia2")
        dataset_name = f"{parts[0]}/{parts[1]}"
        config, split, scenario_id = parts[2], parts[3], parts[4]
    else:
        return None

    return {
        "dataset_name": dataset_name,
        "config": config,
        "split": split,
        "scenario_id": scenario_id,
    }
