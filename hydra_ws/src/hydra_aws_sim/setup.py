import os
from glob import glob

from setuptools import setup

package_name = "hydra_aws_sim"


def files(pattern):
    """glob() restricted to regular files (skips __pycache__ and other dirs)."""
    return [f for f in glob(pattern) if os.path.isfile(f)]


def tree(src, dest):
    """data_files entries that mirror directory `src` into share/<pkg>/<dest>."""
    out = []
    for root, _, files in os.walk(src):
        if files:
            rel = os.path.relpath(root, src)
            out.append((os.path.normpath(os.path.join("share", package_name, dest, rel)),
                        [os.path.join(root, f) for f in files]))
    return out


setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", files("launch/*")),
        ("share/" + package_name + "/config", files("config/*")),
        ("share/" + package_name + "/worlds", files("worlds/*")),
        ("share/" + package_name + "/scripts", files("scripts/*")),
    ]
    + tree("models", "models"),
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "label_relay = hydra_aws_sim.label_relay:main",
            "tour_driver = hydra_aws_sim.tour_driver:main",
        ],
    },
)
