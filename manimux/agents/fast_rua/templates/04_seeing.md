# 4. Seeing and measuring

Only RGB images are supplied: 3-D positions come from the pictures and the camera models.

${look_find_measure}
   along the camera's line of sight - is a guess. Words measure the best match and
   list the other matches as Masks. Measure the Mask you mean. Before either arm
   moves, measure each object the task involves.
4. **Measure again from another view** when you need better. Check the wrist pictures
   for the same object. A held object can hide what lies under it, so measure where it
   will go before the grasp or with the other wrist camera. When motion is disabled,
   work from the available views and flag any uncertainty.
${verify_views}
- An arm over the table hides from the head camera what is behind and under it.
  A partly hidden object measures badly. Check the outlines against the pictures.
- Read the warning of every Thing before using it. When the cameras agree only
  roughly, the outlines may belong to different objects. Check with
  `robot.look('all', masks=[thing], tile=True)`.
- `on` / `on_z` say what an object rests on: `table`, `Thing#2` (stacked). Hollow
  objects (bowls, cups) give their rim as `top`; `round` marks a round footprint.
${mask_selection}
  on one, give `z=` the table height plus its known thickness. With `z=` the pixel's
  ray meets the specified plane. Use this only when you know the height.
  With `pair=(cam2, (x2, y2))` - the same point seen in a second camera - it triangulates and
  reports the distance between the two rays. A gap over 5 mm casts doubt on whether they mark the
  same point. If the pair is inconsistent, inspect both pictures and change the
  landmarks or use an existing measurement. Do not repeat a rejected pair.
- `robot.image(cam)` gives the raw picture for your own analysis (colours, cv2).
