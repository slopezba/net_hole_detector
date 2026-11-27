cmake_minimum_required(VERSION 3.8)
project(net_hole_detector)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/BoundingBox.msg"
  "msg/BoundingBoxArray.msg"
  "msg/Detection3D.msg"
  "msg/Detection3DArray.msg"
  "msg/NetStats.msg"
  DEPENDENCIES std_msgs
)

# rosidl owns net_hole_detector.msg. Install the algorithm under a separate
# namespace without another ament_python_install_package target.
ament_get_python_install_dir(PYTHON_INSTALL_DIR)
install(DIRECTORY src/net_hole_detector_core
  DESTINATION "${PYTHON_INSTALL_DIR}"
  PATTERN "__pycache__" EXCLUDE
)
install(PROGRAMS scripts/detector_node.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config weights DESTINATION share/${PROJECT_NAME})
install(FILES requirements.txt README.md DESTINATION share/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(perception test/test_perception.py
    APPEND_ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  )
endif()
ament_export_dependencies(rosidl_default_runtime)
ament_package()
