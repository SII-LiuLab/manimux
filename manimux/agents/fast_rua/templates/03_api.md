# 3. The `robot` API

Cameras are named 'head', 'left_wrist' and 'right_wrist'. Arms are
'left' and 'right'.

Motion is available only with calibration and explicit permission. Each call returns
when the motion is done. Home belongs to the operator.

| call | what it does | returns |
|---|---|---|
| `robot.goto(arm, xyz, pitch=, yaw=, roll=)` | moves the grasp point by joint interpolation | Move |
${relative_move}
| `robot.gripper(arm, opening)` | 'open', 'close' or 0..1, separately from goto | Grip |
| `robot.wait(n)` | waits 1..60 control ticks and refreshes the observation | Waited |

${observation_api}

Move reports `.at`, `.angles` and `.steps`. Grip reports `.opening` and estimated
`.width_m`. Holding and contact are unknown. Confirm the outcome visually.

```
Thing#3 'red cup'  center (0.112, -0.083, 0.045)  top 0.080  size 0.071×0.069×0.071 round  grip_yaw any  on table  2 views (head, left_wrist) ±3mm
```
${measurement_fields}
Spot (0.112, -0.083, 0.080) from head (412, 220) on the same surface in head and left_wrist  (~1.6 mm per pixel)
```

Errors are Python exceptions. Read the message and change the failed call.
`NotExecuted` means the requested action did not run. Respect disabled permissions.
