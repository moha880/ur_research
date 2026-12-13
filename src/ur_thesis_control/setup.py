import os
from glob import glob

from setuptools import setup

package_name = "ur_thesis_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="you@example.com",
    description="Pick-and-place, recovery strategies and benchmark runner for a simulated xArm 6",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "send_trajectory = ur_thesis_control.send_trajectory:main",
            "pick_place = ur_thesis_control.pick_place:main",
            "benchmark = ur_thesis_control.benchmark:main",
            "teleop = ur_thesis_control.teleop:main",
            "copilot = ur_thesis_control.copilot:main",
            "delay_relay = ur_thesis_control.delay_relay:main",
        ],
    },
)
