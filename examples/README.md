# Example Workflows

This folder contains example ComfyUI workflow templates for Eric Color Correction.

These examples are written as ComfyUI prompt/API JSON templates so the node wiring is explicit and easy to inspect in version control.

## Included Examples

### Workflow Preview

![Example workflow](workflows/workflow.png)

### Example Images

Color cast removal:

![Color cast removal](color_cast_removal.png)

Skin tone adjustments:

![Skin tone adjustments](Skin_tone_adjustments.png)

Face parsing and skin parsing:

![Face parsing and skin parsing](Face_Parsing_and_skin_parsing.png)

Vectorscope info:

![Vectorscope info](Vectorscope_info.png)

- `workflows/portrait_face_parsing_api.json`
  - Single-image portrait cleanup using Face Parsing Skin Mask.
  - Runs analyzer before and after correction.

- `workflows/portrait_mediapipe_api.json`
  - Single-image portrait cleanup using MediaPipe Skin Mask.
  - Good lightweight starting point for face-focused corrections.

- `workflows/two_image_batch_mask_propagation_api.json`
  - Demonstrates `MaskBatchPropagate` on a simple two-image batch.
  - Useful as a starting point for short sequences or matched stills.

- `workflows/reference_transfer_saved_correction_api.json`
  - Demonstrates `ApplySavedCorrection`.
  - Measure and compute on a reference image, then transfer the same correction to a target image.

## How To Use

1. Put your source images in ComfyUI's `input` folder.
2. Open the JSON file and replace the placeholder filenames with your own.
3. Load or rebuild the graph in ComfyUI using the same node connections shown in the template.
4. Queue the workflow and inspect the saved output images.

## Placeholder Filenames Used

- `portrait_input.png`
- `reference_portrait.png`
- `target_portrait.png`
- `shot_a.png`
- `shot_b.png`

## Notes

- `ColorCastRemover` is set to `skin_guided` in the examples, so a skin mask is provided in each workflow.
- `SkinToneCorrector` and `SkinLuminanceAdjust` use the recommended `combined` detection mode when a mask is available.
- First-run performance may be slower for workflows that use model-based mask generation.
