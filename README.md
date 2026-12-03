# Knee segmentation release

Standalone inference application for knee cartilage and meniscus segmentation.
This directory is the application/repository root. Keep its files and
subdirectories together; paths are relative to the application, and the research
checkout is not needed. Trained weights are distributed separately and excluded
from Git.

## Installation

Install MRIForge with I/O and PyTorch support, plus nvidia-ml-py:

```bash
python -m pip install "mriforge[io,torch]" nvidia-ml-py
```

Alternatively, install all MRIForge extras:

```bash
python -m pip install "mriforge[all]" nvidia-ml-py
```

Both options include the dependencies required for segmentation.
nvidia-ml-py provides GPU monitoring and CLI automatic GPU selection.

For GPU inference, use a CUDA-enabled PyTorch installation compatible with the
server's NVIDIA driver.

## Model weights

Place the separately supplied checkpoints in the application root's
`weights/cartilage/` and `weights/joint/` directories. Each directory already
contains its `manifest.json` and checkpoint checksums.

```text
weights/
  cartilage/
    manifest.json
    SHA256SUMS
    cartilage_expanded_corrected.pt
  joint/
    manifest.json
    SHA256SUMS
    joint_unet2_expanded_corrected.pt
```

- **Cartilage weights** use the expanded corrected four-echo UNet2 at epoch 8
  for labels 1 and 2.
- **Joint weights** use the expanded corrected four-echo UNet2 at epoch 14.
  The combined pipeline uses its meniscus labels 3 and 4. Mean meniscus Dice
  increased from 0.7423 to 0.7842 on the same 13 held-out scans.

```bash
cp /path/to/cartilage_expanded_corrected.pt weights/cartilage/
cp /path/to/joint_unet2_expanded_corrected.pt weights/joint/
```

Keep the supplied filenames. The UI and CLI read `default_checkpoint` from
each catalog. Inference checks the chosen file's SHA-256 against its manifest
and loads the checkpoint strictly. Git includes the manifests and network
definitions. Checkpoint files are distributed separately.

Optional alternatives in `weights/cartilage/` include `cartilage_only.pt`,
`top3_unet2_4echo.pt`, `top1_unet_4echo.pt`, and `top2_unet2_3echo.pt`.
`weights/joint/` also supports the corrected UNet `joint_expanded_corrected.pt`
and `joint_unet_4echo_five_losses.pt`.

Reload the UI after adding checkpoints. Choose an installed alternative in
**Networks** or set `CARTILAGE_MODEL_PATH` and `MENISCUS_MODEL_PATH` for the CLI.
Custom checkpoint locations need a matching `manifest.json` beside the file.

## Add or replace a trained checkpoint

From this release directory, install the best checkpoint from a completed
training run:

```bash
python install_model.py --task cartilage \
  --run-dir /path/to/cartilage_run --name cartilage_v2
```

This uses `checkpoints/best.pt` and the adjacent `manifest.json` from that run.
Use `--checkpoint last` or `--checkpoint epoch_007.pt` to choose another export.
You can also point directly to an exported checkpoint:

```bash
python install_model.py --task meniscus \
  --model-path /path/to/joint_run/checkpoints/best.pt \
  --name joint_v2 --make-default
```

Without `--make-default`, the new checkpoint is an option in **Networks** and
the current default stays selected. Use `--replace` to replace different
weights or settings under an existing name. Reload the UI after installing.

The installer verifies the source checksum and loads the weights strictly on
CPU. It copies the checkpoint into `weights/cartilage/` or `weights/joint/` and
updates that catalog, its checkpoint checksums, and the release metadata and
checksums. Commit the changed manifests and checksum files when publishing the
new catalog. The checkpoint files remain Git-ignored.

## Start the browser UI

From the release directory on the server:

```bash
python start_ui.py
```

Optional initial browser directory and port:

```bash
python start_ui.py --start-dir /path/to/MRI_data --port 8501
```

Keep the terminal running and open the FULL printed URL, including its token.
For a remote server, run this in a separate terminal on your workstation:

```bash
ssh -N -L 8501:127.0.0.1:8501 USER@SERVER
```

Replace USER@SERVER with your normal SSH destination. Then open the printed
localhost URL in your workstation browser. Ctrl+C stops the UI and its active run.

Open **Browse MRI…** to choose **NIfTI file** or **GRE DICOM folder** inside the
server picker. Click a folder in the displayed path to jump to it, or paste a
directory path and press Enter. The MRI and output pickers each remember their
last folder while the page is open.

Choose an output parent folder, enter a new results folder name, and set the
compute device, meniscus correction radius, and all-echo output option.
**Refresh GPUs** sits beside the compute device dropdown and updates the list.
Auto uses the visible GPU with the most free memory when a run starts. You can
also select CPU.

**Networks** sits directly above **Run segmentation**. The cartilage and
meniscus selections are independent. **Progress** shows the current step,
errors and saved outputs. Expand **Processing log** to read or save the log.

The UI uses the launching Python environment and the GPUs visible to that
session.

## GRE DICOM input

Open **Browse MRI…**, choose **GRE DICOM folder** under **Input format**, and
navigate to the folder containing one GRE magnitude series with all its echoes.
Click **Use this folder**, then choose your output parent and new results folder
name and run segmentation.

MRIForge converts the series first. The UI saves these files in the results
folder and uses that NIfTI for both networks and the all-echo mask:

- `converted_input/gre.nii.gz`
- `converted_input/gre.json` (MRIForge metadata)

Conversion appears as the first progress step and supports Stop run. The
existing cartilage, joint, correction, merge and optional all-echo stages then
follow. DICOM input has six steps with all-echo output, or five without it.

Select the actual series folder containing the files, rather than a parent
patient/study folder. Mixed series are rejected instead of silently choosing
one. Converted images must have nonempty spatial dimensions and enough echoes
for both selected networks. The defaults require at least seven echoes.
Conversion failures stop the run before inference.

**Always use the MRIForge DICOM-to-NIfTI converter for compatible results, even
when preparing NIfTI input separately.** Keep its echo ordering and geometry;
use the resulting NIfTI directly, without additional reorientation or resampling.

For manual conversion with MRIForge:

```bash
mriforge-dicom-to-nifti /path/to/GRE_DICOM_series /path/to/multi_echo_GRE.nii.gz
```

See the [MRIForge conversion documentation](https://pypi.org/project/mriforge/).
The release adapter is
`verified_meniscus_and_cartilage_models_2026-11-11/convert_gre_dicom.py`;
it calls `mrif.utilities.io.dicom_to_nifti` in the UI's Python environment.
The UI leaves source DICOM files unchanged and preserves the converted files.

## Run the pipeline without the UI

The Bash launcher takes a NIfTI file. For DICOM input, convert with MRIForge
first using the command above, or use the UI for automatic conversion.

```bash
bash run_segmentation.sh /path/to/multi_echo_GRE.nii.gz /path/to/new_results
```

The optional third argument selects the device and defaults to `auto`. The
optional fourth argument sets the correction radius in mm and defaults to 1.0.

```bash
bash run_segmentation.sh /path/scan.nii.gz /path/new_results cuda:1 1.0
```

ALL_ECHOES=0 omits the fifth step. PYTHON_BIN selects a Python executable.
CARTILAGE_MODEL_PATH and MENISCUS_MODEL_PATH can independently override the
checkpoint paths. Each needs a matching manifest.json beside it. The combined
launcher resolves `auto` once and sends both models to that device. The GPU query
uses NVML. Choose `cpu` or `cuda:N` to select a device explicitly.

Stages:

1. Cartilage-only inference with the expanded corrected UNet2, echoes [0,2,4,6].
2. Joint inference for menisci with the expanded corrected UNet2, echoes [0,2,4,6].
3. Automatic meniscus correction and extraction of labels 3/4.
4. Merge with cartilage labels 1/2, flagging overlaps as label 5.
5. Optional repetition of the merged mask across every input echo.

Saved outputs:

- cartilage_only.nii.gz
- meniscus_only.nii.gz
- merged_cartilage_meniscus.nii.gz
- merged_cartilage_meniscus_all_echoes.nii.gz (when enabled)
- merged_cartilage_meniscus_merge.json

Existing output files are refused. The raw joint prediction is temporary and is
removed when the launcher exits. No residue-review directory is generated by
the combined pipeline. Keep the 3-D masks for further processing; the repeated
4-D mask is for viewing on all echoes.

## Current automatic meniscus treatment

Trusted references default to the largest original component of each meniscus.
The script uses 26-connectivity and physical voxel spacing. It first corrects
label-3 residue toward trusted label 4, then inspects original label-4 residue
near trusted label 3. References are fixed before either pass.

Proximity relabelling requires 90% of component voxels to be within the chosen
radius and closer to the opposite trusted meniscus by more than 0.5 mm.

An additional rule selects whole unprotected original label-4 clusters if ANY
part comes within 1.0 mm of trusted label 3. A selected cluster is removed, then
restored WHOLE as label 3 if it touches corrected label 3 from at least TWO of
six face directions. The directions can be adjacent or opposite; diagonal-only
contacts do not count. Contacts are measured before repair, so filling cannot
spread iteratively. Clusters with fewer contacts stay background. Cartilage,
original background and both trusted menisci are protected.

To rerun this on an available original joint mask without inference:

```bash
python verified_meniscus_and_cartilage_models_2026-11-11/correct_meniscus_residue.py \
  --input /path/original_joint_mask.nii.gz --radius-mm 1.0 \
  --output /path/new_meniscus_only.nii.gz --meniscus-only
```

The standalone script also supports optional review outputs via --output-dir,
custom trusted component ranks, --one-way, --no-hole-repair, and
--erase-label4-near-label3-mm (0 disables the additional removal rule).
Use --help for the complete interface.

Repeat only the merge after optional cleanup:

```bash
python verified_meniscus_and_cartilage_models_2026-11-11/merge_cartilage_meniscus.py \
  --cartilage-mask /path/cartilage_only.nii.gz \
  --meniscus-mask /path/meniscus_only.nii.gz \
  --output /path/new_merged.nii.gz --no-overlap-map
```

Repeat an updated merged mask across echoes:

```bash
python verified_meniscus_and_cartilage_models_2026-11-11/repeat_mask_across_echoes.py \
  --mask /path/new_merged.nii.gz --reference /path/original_MRI.nii.gz
```

## Optional interactive cluster trimming

```bash
bash verified_meniscus_and_cartilage_models_2026-11-11/postprocess_interactive.sh /path/mask.nii.gz
```

This creates review/ beside the mask and waits for visual inspection of the
four numbered tissue maps. IDs 1-6 are individual clusters; ID 7 groups the rest.
It asks which IDs to remove from each tissue and records each cleaned pass.
The shared implementation is in segmentation_postprocessing/. Cartilage-only
trimming is also available in verified_cartilage_models_2026-11-10/.
These tools do not resolve merged overlap label 5.

## Models and manifests

The catalog lists the model architecture, label count, echo indices, residual
units, normalization, crop/window sizes and SHA-256 checksum for each file.
The default cartilage network has three output classes. The joint network
has five. The combined runner uses both through the shared inference script.

To run just the raw joint model:

```bash
bash verified_meniscus_and_cartilage_models_2026-11-11/run_inference.sh /path/scan.nii.gz /path/results auto
```

Both runners use the shared `torch_unet.py` class in the release root. It
reproduces the archived MONAI UNet/UNet2 definitions using standard PyTorch
layers: three output classes for cartilage, five for joint/meniscus. MONAI is
not imported or required at runtime. Existing checkpoints load strictly without
conversion or retraining. Keep `torch_unet.py` with the release.

This adaptation preserves module names, residual/skip paths, padding,
InstanceNorm3d and scalar PReLU. MONAI attribution and the Apache 2.0 license
are in THIRD_PARTY_NOTICES.md and licenses/MONAI-LICENSE.txt.

Custom checkpoints need the architecture and manifest fields described
above, with the expected number of output classes for their role.

## Input and system requirements

- GRE magnitude DICOM series folder (UI), or original 4-D GRE NIfTI with echoes
  last. Always use MRIForge for DICOM-to-NIfTI conversion and retain its layout.
- At least seven echoes for the default networks. GRE matrices can be rectangular and
  can have odd X/Y sizes or a different slice count. Inference center-pads smaller
  in-plane views, center-crops larger views as in training, and pads the final slice
  window as needed. The output mask keeps the input shape and affine. Voxels outside
  the center crop are background. Accuracy can vary with voxel spacing, orientation,
  and how well the scan centers the knee.
- MRI/masks on matching spatial grids. No registration/resampling is performed.
- Valid spatial units for distance-based correction; the standalone correction
  accepts explicit --spacing-mm when units are unknown.
- Labels: 0 background, 1 femoral cartilage, 2 tibial cartilage, 3/4 menisci,
  5 unresolved cartilage/meniscus overlap. Medial/lateral mapping is not asserted.
- Python 3.10+ code syntax; exact deployment Python/package versions pending.
- Direct inference/postprocessing packages: torch, numpy, scipy, nibabel.
- DICOM conversion also requires MRIForge I/O support (`mriforge[io]`), including
  pydicom and SimpleITK; both installation commands above already include it.
- MONAI is optional, used only by the developer reference-parity test.
- nvidia-ml-py provides GPU utilization reporting and the command-line
  launcher's automatic GPU selection. The UI names missing packages beside the
  compute-device dropdown. A compatible NVIDIA driver and CUDA-enabled PyTorch
  installation are required for GPU inference.
- Linux, Bash and standard Unix utilities; a browser for the UI. SSH tunnelling
  is useful for remote access. Native Windows deployment is not the target.

No Streamlit, Flask, Jupyter, pandas, cmpl or original internal_libs are needed.
Install dependencies using either command in the Installation section.
Exact dependency versions are not pinned; no requirements lock or Conda
environment file is included.

## Integrity and checks

From the release root on Linux:

```bash
sha256sum -c SHA256SUMS
```

The root checksum file covers the published code, documentation and manifests;
it excludes itself, trained weights, Git metadata and generated Python caches.
It can be checked before obtaining the weights. The weights/cartilage and
weights/joint folders each have a separate weight-only SHA256SUMS for checking the checkpoints after copying them. copy_provenance.json records the
source files and their initial copy hashes. release_manifest.json identifies
the current defaults and records the history of the inference release. The initial-copy hashes remain historical; use
SHA256SUMS to verify the current release.

Tests use synthetic masks/tensors/DICOM headers and mocked conversion,
pipelines and GPUs, with no patient data or MRI inference. DICOM tests call a
mock MRIForge writer and check ordering, geometry preservation, failure and
cancellation behavior. Network tests load checkpoints without a forward pass and compare
randomly initialized networks on small synthetic tensors. The reference-parity
test is skipped when optional MONAI is absent; it is not a deployment dependency.
The checkpoint-loading test runs when all catalog checkpoints are available
in weights/cartilage and weights/joint:

```bash
python -B -m unittest discover -s verified_meniscus_and_cartilage_models_2026-11-11/tests -p 'test_*.py' -v
```

Optional browser-logic tests (Node is needed only for these checks):

```bash
node verified_meniscus_and_cartilage_models_2026-11-11/tests/test_device_dropdown.js
node verified_meniscus_and_cartilage_models_2026-11-11/tests/test_model_selection.js
node verified_meniscus_and_cartilage_models_2026-11-11/tests/test_dicom_input.js
```
