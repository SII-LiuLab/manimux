"""Build the YAM system prompt from Fast-RUA's dual-arm RGB instructions."""

from pathlib import Path
from string import Template

from rua_harness.runtime import card


def render_prompt() -> str:
    source = card.system_prompt("robodojo")
    template = card.system_prompt(str(Path(__file__).with_name("templates").resolve()))

    def section(start: str, stop: str | None = None) -> str:
        try:
            begin = source.index(start)
            end = source.index(stop, begin) if stop else len(source)
        except ValueError as exc:
            raise RuntimeError(f"Review YAM prompt after Fast-RUA update near {start!r}") from exc
        return source[begin:end].rstrip()

    return Template(template).substitute(
        python_session=section("where `robot`, `np`", "How the episode ends"),
        sandbox=section("The session is sandboxed", "# 2. The world"),
        world=section("# 2. The world", "- The table top is at"),
        pixels=section("- Pixels are (x, y)", "- Motions drive"),
        orientation=section("- Orientation is three angles", "  Both arms start level"),
        yaw=section("- Pointing straight down, `yaw`", "  Within 10 degrees"),
        relative_move=section("| `robot.goto(arm, by=", "| `robot.goto(..., dry_run"),
        observation_api=section("Seeing and measuring - no steps used", "```"),
        measurement_fields=section("`.center` (x, y, z:", "Spot (0.112"),
        look_find_measure=section("A good order of work:", "   along the camera's line of sight"),
        verify_views=section("5. **Check before committing**", "- At the start the wrist cameras"),
        mask_selection=section("- A mask is the best match", "  on one, give"),
        grasp_types=section("- Long things:", "- Carry high enough"),
        stacking=section("- Stacking: aim", "- Re-tilting"),
        release_yaw=section("- A held object turns", "- Thin flat things"),
        handover=section("- When the arm that holds it", "- Keep the arm that is not working"),
        check_result=section(
            "- After grasping, placing or pushing,", "- Several motions in one cell"
        ),
        recovery=section('- For "in" (a hole', "- A dropped or knocked-over"),
        tool_call=section("Before the tool call, you may"),
    )
