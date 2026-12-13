#!/bin/bash
# Start Isaac Sim with its built-in ROS 2 Humble libraries.
# First remove any system ROS settings: Isaac Sim uses Python 3.11, system ROS Humble uses 3.10,
# and mixing them breaks ROS extensions such as Simulation Control.
unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH ROS_VERSION ROS_PYTHON_VERSION
export LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v -e "^/opt/ros" -e "_ws/install" -e "^$" | paste -sd: -)
source ~/isaacsim-env/bin/activate
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$HOME/isaacsim-env/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
isaacsim "$@"
