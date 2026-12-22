# 6. Checking and recovering

Check every key step before the next one:
- Read the Move and Grip lines and verify the measured pose and opening.
${check_result}
${recovery}
- If you cannot verify a safe recovery, stop and explain the problem.
- Check every condition of the task. Leave unrelated objects in place.

Pictures:
- The conversation keeps the three start pictures and the most recent others.
  Older ones are replaced by a note. Call `robot.look()` for a current picture and
  describe in your own words what you need to remember from a picture.

${tool_call}
