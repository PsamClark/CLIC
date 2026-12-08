"""
Experiment Configuration and Evaluation Collation.

This module provides utilities for:
    - Generating unique experiment identifiers
    - Storing configuration metadata in JSON
    - Saving image and sinogram data to HDF5
    - Aggregating clustering scores across experiments
    - Flattening nested config dictionaries for tabular export

Outputs:
    - Configs stored in Configs/{exp_id}.json
    - Image data stored in {exp_id}/batch0_images.hdf5
    - Aggregated scores saved to {cwd.name}_cs.csv

Dependencies:
    - random
    - string
    - glob
    - pathlib
    - json
    - pandas
    - h5py
    - metrics.score_clustering
"""

import json
import warnings
import random
import string
from glob import glob
from pathlib import Path, PurePath
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, ValidationError

from .analysis.metrics import score_clustering


class Config(BaseModel):
    dataset: PurePath = Field("", description="data_path")
    num: PositiveInt = Field(1000, description="dataset size")
    batch_size: int | None = Field(None, description="Batch size")
    downscale: PositiveFloat = Field(1, description="downscaling")
    tightmask: Any | None = Field(None, description="apply tightmask")
    filter_method: str = Field("butter", description="bandpass filter method")
    lowpass: int | None = Field(None, description="lowpass filter value in angstrom")
    highpass: int | None = Field(None, description="highpass filter value in angstrom ")
    pixel_size: PositiveFloat = Field(1, description="pixel size")
    apply_ctf_correction: bool = Field(False, description="perform ctf correction")
    centre_particles: bool = Field(
        False, description="centre particles based on Class2D"
    )
    snr: float | None = Field(None, description="snr ratio to add noise to the image")
    model: str = Field("UMAP", description="Model type")
    cluster_method: str = Field(
        "hdbscan", description="method of clustering when unknown clusters"
    )

    lines: PositiveInt = Field(120, description="number of sinogram lines")
    comps: list[PositiveInt] = Field(
        [3, 2], description="number of dimensions to reduce to"
    )
    nearest_neighbours: PositiveInt = Field(
        15, description="nearest neighbours (for UMAP and LLE)"
    )
    min_distance: PositiveFloat = Field(0.15, description="minimum distance (for UMAP)")

    clusters: PositiveInt | None = Field(2, description="number of clusters")
    gpu: bool = Field(False, description="use GPUs")
    save_model: bool = Field(False, description="save model")


def random_string(length: int) -> str:
    """
    Generate a random alphanumeric string of specified length.

    Args:
        length: Desired length of the string.

    Returns:
        A random string containing letters and digits.
    """
    return "".join(
        random.choice(string.ascii_letters + string.digits) for _ in range(length)
    )


def store_config(config: Any, exp_id: str,config_path = "Configs") -> None:
    """
    Store experiment configuration to a JSON file.

    Args:
        args: Parsed arguments or config object with required attributes.
        exp_id: Unique experiment identifier.

    Returns:
        None
    """
    config_dict = config.model_dump()
    for key, val in config_dict.items():
        if isinstance(val, PurePath):
            config_dict[key] = str(val)

        if isinstance(val, list):
            config_dict[key] = ",".join([str(i) for i in val])

    config_dir = Path(config_path)
    config_dir.mkdir(exist_ok=True)

    with open(config_dir.joinpath(f"{exp_id}.json"), "w") as confile:
        json.dump(config_dict, confile, indent=4)


def load_config(fpath):

    try:
        with open(fpath, "r") as conffile:
            conf = json.load(conffile)

            if len(conf["dataset"]) == 0:
                raise ValueError("dataset path not provided!")

            if isinstance(conf["comps"], int):
                conf["comps"] = str(conf["comps"])
            if isinstance(conf["comps"], (int, str)):
                conf["comps"] = [int(i) for i in conf["comps"].split(",")]
            config = Config(**conf)

        return config

    except ValidationError as e:
        raise ImportError(f"config_file is invalid: {e}")


def store_images(all_ims: Any, all_sinos: Any, exp_id: str) -> None:
    """
    Store image, sinogram, and ID data in a PNG.

    Args:
        all_ims: Array of images.
        all_sinos: Array of sinograms.
        all_ids: Array of identifiers.
        exp_id: Unique experiment identifier.

    Returns:
        None
    """
    plt.imshow(all_ims[0])
    plt.savefig(f"{exp_id}/sample_image.png")
    plt.close()

    plt.imshow(all_sinos[0])
    plt.savefig(f"{exp_id}/sample_sino.png")
    plt.close()


def collate_scores(config_path = "Configs") -> None:
    """
    Aggregate clustering scores and configuration features across experiments.

    Returns:
        None
    """
    experiments = Path(config_path).glob("*.json")

    out_list: list[list[Any]] = []

    for exp_conf in experiments:
        exp_id = Path(exp_conf).stem

        config = load_config(exp_conf)

        score = score_clustering(exp_id)
        if score is None:
            print("no score")
            continue
        features, out_list = pop_features(config, score, out_list, exp_id)
    if "features" not in locals():
        raise ArithmeticError("no scores calculated")

    features.append("accuracy")
    features.insert(0, "exp_id")
    out_df = pd.DataFrame(data=out_list, columns=features)

    cwd = Path.cwd()
    out_df.to_csv(f"{cwd.name}_cs.csv", index=False)


def collate_configs(config_path = "Configs") -> None:
    """
    Aggregate clustering scores and configuration features across experiments.

    Returns:
        None
    """
    config_dir = Path(config_path)

    if not config_dir.is_dir():

        raise FileNotFoundError("Directory does not exist")
    experiments = Path(config_path).glob("*.json")
    out_list: list[list[Any]] = []
    print()
    for exp_conf in experiments:
        print(exp_conf)
        if not exp_conf.is_file():
            print("hello")
            warnings.warn(f"{str(exp_conf)} not found.", UserWarning)
            continue
        exp_id = Path(exp_conf).stem

        config = load_config(exp_conf)
        print(config)
        conf_dict = config.model_dump()
        features = list(conf_dict.keys())
        values = list(conf_dict.values())
        values.insert(0, exp_id)
        features.insert(0, "exp_id")
        out_list.append(values)
    if "features" not in locals():
        raise FileNotFoundError("No configuration files found.")    
    out_df = pd.DataFrame(data=out_list, columns=features)

    cwd = Path.cwd()
    print(cwd)
    out_df.to_csv(f"{cwd.name}_config_log.csv", index=False)


def pop_features(
    config: dict[str, Any], score: float, out_list: list[list[Any]], exp_id: str
) -> tuple[list[str], list[list[Any]]]:
    """
    Populate feature list with config values and clustering score.

    Args:
        config: Configuration dictionary.
        score: Clustering score for the experiment.
        out_list: Accumulated list of experiment results.
        exp_id: Unique experiment identifier.

    Returns:
        A tuple containing:
            - features: List of feature names.
            - out_list: Updated list of experiment results.
    """

    conf_dict = config.model_dump()
    features = list(conf_dict.keys())
    values = list(conf_dict.values())
    values.append(score)
    values.insert(0, exp_id)
    out_list.append(values)

    return features, out_list
