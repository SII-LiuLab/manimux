# Pi05 on Flexiv with OmniGripper

The public [example study](../../../../manimux/configs/lists/example-flexiv-pi05-models.yaml)
provides joint/EE and Serial/RTC configurations. Model recipes are templates at
`configs/policy/pi05/flexiv/stack_cube/{joint,ee-umi}.yaml`; they do not select a
private training run. Supply the actual checkpoint, normalization, training profile
and model identity in a private recipe with station-bound artifact paths.

## Contract

Joint output contains seven joint positions and one normalized opening per arm.
The EE profile uses the declared per-arm base pose convention and flange frame;
its adapter performs the configured IK conversion. Preserve the model's state
encoding, camera order, relative-action anchor, horizon and action interval.

The examples disable execution until the installation is qualified. Controller
configuration, gripper calibration and device connections belong to the private
station. The assembly owns geometry and shared physical lifecycle behavior.

## Inference and execution

Serial executes the selected prefix before requesting another prediction. RTC
retains the full prediction, requests at the configured source-progress threshold
and conditions on its surviving remainder. Conditions use robot units before the
backend's ordinary normalization. Live capabilities decide sampler availability;
do not infer PyTorch RTC support from a JAX recipe.

The EE examples expose chunk IK and the existing differential-IK option. Keep the
shared IK failure policy, gripper behavior and command limits unchanged when
comparing algorithms. A configured limit or successful offline solve is not a
physical qualification.

## Installation workflow

Resolve the example and a private station using `manimux inspect`; run camera and
model `--check` modes before loading services. Follow the
[shared launch guide](../../../../guideline.html#launch) for the separate camera,
model, RoboGUI and runtime processes. Obtain operator authorization before any
connection or motion. Keep checkpoint selection, trial results, calibration
receipts and diagnostic histories in ignored local records.

Use manual model and runtime commands with matching `--experiment-id` values
for different recipes. A request to switch experiments does not authorize
automatic model replacement. Enable on-demand deployment only on explicit request.
