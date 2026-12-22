${world}
- Read table Z and the starting grasp poses from the task card. Use the calibrated world
  frame shared by both arms. Read current camera poses with `robot.camera(cam)`.
- The head camera is fixed above the table. The left arm is on the left of the head
  picture. Each arm carries a wrist camera above its gripper.
${pixels}
- Motions drive the YAM grasp point between the finger pads. Allow clearance for
  fingertips beyond the grasp point, the wrist camera and the entire arm.
${orientation}
${yaw}
- Angles you leave out of a motion keep the current measured orientation.
  Check `robot.state()` before planning the next motion.
