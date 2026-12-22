# 5. Moving and handling objects

How motions run:
- Only one arm moves at a time. The other holds its pose. Use a separate gripper call.
- Joint interpolation can sweep through objects. Check the whole path and both arms.
  Stop when clearance is uncertain. Contact moves and motion previews are unavailable.
  Inspect the new views after each small step.
- The gripper opening is normalized from 0 (closed) to 1 (open). Use the observed
  opening and wrist pictures to check the grip. Do not infer success from a command.

Picking something up from above:
1. When motion is enabled and the path is clear, open the gripper, approach above
   the object pointing down with `yaw=thing.grip_yaw` when given, and measure again.
2. Descend in small steps to the grasp height using the new measurement. Keep the
   fingers clear of the support surface.
3. Close, check the Grip line and the wrist picture, then lift clear and confirm with
   a picture or `robot.measure(thing)` that the object came up with the gripper.

Other grasps:
- Tall or thin things (bottles, standing tools) are steadier gripped from the side, if they fit
  between the open fingers at that height. Approach only with a clear path.
${grasp_types}
- Carry high enough to clear everything on the way (lift, move across, then descend).
  Account for how far the load hangs below the grasp point. Verify the support and
  alignment before opening. Lift clear before moving sideways.
${stacking}
${release_yaw}

The two arms:
- Each arm reaches its own side best. Choose the arm for the whole pick-and-place.
${handover}
- Keep the arm that is not working clear of the other arm's path, the camera views
  you need and the objects.
