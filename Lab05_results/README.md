# Lab 05 — AIOT | Raspberry Pi 4 ARM64 + ONNX Runtime CPU

## A. Kaggle host (BT1–2)
Import `Lab05_AIOT_Kaggle.ipynb` in a new CPU notebook. Internet ON. Add 3 datasets:
1. `Lab04_outputs.zip` from the **executed** Lab 4 (not the .ipynb).
2. `Lab03_outputs.zip` (VNTS fixed split `report/vnts_split.csv`).
3. Original `vnts_classification` crop dataset (same as Lab 4).

Run All. It produces `/kaggle/working/Lab05_portable.zip` with both datasets' full validation/test images, ONNX models, contract.json, SHA256, golden.npz (32 validation images), host logs and target source. GTSRB is downloaded by torchvision using exactly the Lab 4 split method (seed 42; 5328 validation and 12630 test). GTSRB download may need Internet or a pre-populated `GTSRB_ROOT`. Source notebook contains all scripts; no need to upload the source ZIP separately. Do not change dataset order or labels. Keep Lab04 output ZIP on laptop for checkpoints; target does not require torch.

## B. Laptop smoke test (BT2)
Download/extract `Lab05_portable.zip`. In PowerShell (Windows), cd to the folder containing `src`, `bundles` and README:
```
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-edge.txt
.\.venv\Scripts\python.exe src/edge.py --out outputs/laptop environment
.\.venv\Scripts\python.exe src/edge.py --out outputs/laptop golden
.\.venv\Scripts\python.exe src/edge.py --out outputs/laptop image --dataset vnts
.\.venv\Scripts\python.exe src/edge.py --out outputs/laptop image --dataset gtsrb
```
Use an installed compatible Python version instead of `-3.11` if necessary. Laptop tests do not replace Pi tests.

## C. Transfer and install on Raspberry Pi (BT3)
Use Raspberry Pi OS 64-bit, adequate power, cooling, free disk and a USB UVC camera. Enable SSH in Raspberry Pi Imager or configuration. On Pi terminal: `hostname -I`, `uname -m` (expect `aarch64`), `python3 --version`. On Windows PowerShell, in the folder with ZIP:
```
scp Lab05_portable.zip YOUR_PI_USER@YOUR_PI_IP:~/
ssh YOUR_PI_USER@YOUR_PI_IP
```
Replace placeholders with actual username/IP. On Pi (SSH terminal):
```
mkdir -p ~/Lab05
unzip ~/Lab05_portable.zip -d ~/Lab05
cd ~/Lab05
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-edge.txt
python -c "import onnxruntime as o, cv2; print(o.__version__,o.get_available_providers(),cv2.__version__)"
python src/edge.py environment
python src/edge.py golden
python src/edge.py image --dataset vnts
python src/edge.py image --dataset gtsrb
```
If venv is unavailable, install OS package `python3-venv` using an authorized administrator. If ORT wheel unavailable, check ARM64 and Python version; use compatible Raspberry Pi OS/Python/ORT wheel; never use x86 wheel. Default OpenCV package is headless for SSH. For local desktop display, uninstall `opencv-python-headless` then install compatible `opencv-python` (or use system OpenCV with an appropriate venv). Do not install both OpenCV wheel variants together. `--display` requires a graphical desktop; `--record` works headless. Camera CSI may require a Picamera2 adapter; provided code supports USB UVC/video via OpenCV. No hardware result is prefilled.

## D. Validation, thread sweep and test (BT3, BT5, BT6)
```
python src/edge.py bench validation
cat outputs/edge/locked.json
python src/edge.py bench test
python src/edge.py plots
```
Full validation: both FP32 and INT8, threads 1/2/4, each three repetitions, batch=1, warmup=20 before repetitions. May take time. F1 matches Lab 4 (union of truth and prediction labels); per-class recall and confusion matrix use all model labels, missing support has blank recall. Selection: total p95 <=100 ms and Macro-F1 drop <=0.02 (2 percentage points) vs validation FP32; prefer smaller artifact, then faster p95. If no eligible config, select highest validation F1 then lowest p95, explicitly report constraint failure. Lock model, graph/manifest hash, and threads BEFORE test. Test both variants with the selected common thread per dataset, never tune after test. GTSRB official test must have 12630 images. Timing includes decode/preprocess/ORT/postprocess for image benchmark, no GUI; 3 runs, raw per-image timings, mean/p50/p95/max, FPS based on wall time, startup, sampled RSS, thermal. RSS is process memory (may include allocator cache), not model RAM or MCU memory. Governor/throttling are logged if available; power consumption/mode is not measured beyond available system data. Do not claim sensor delay, which is not measured. Keep cooling and background load stable and note conditions in report.

## E. Video and UNKNOWN (BT4)
Record two distinct constant-frame-rate videos (development and independent evaluation). Place a sign/crop centrally inside the square ROI (default 65% of shortest frame dimension); include unknown backgrounds or out-of-class signs. Do not use this classifier as a detector or for vehicle control. Independent evaluation must contain >=20 known and >=10 unknown events. Label using **model index**, not VNTS class-folder name; consult `bundles/vnts/contract.json` index_to_label. Make CSV `dev_events.csv` and `eval_events.csv` with header `event_id,start_ms,end_ms,label_index`. Each event is non-overlapping [start,end) in video time; use literal UNKNOWN for out-of-class. Template provided (header only; annotate your actual clip). Define deadline 1000 ms before measuring. Report event-based false accept, false reject, wrong-class events and delay. CFR assumption: frame index/source FPS for video timestamps; delay measured on media timeline, not sensor-to-decision wall latency.

```
python src/edge.py video --dataset vnts --source dev.mp4 --role dev --record
python src/edge.py events --dataset vnts --role dev --annotations dev_events.csv
cat outputs/edge/vnts_decision_lock.json
```
The dev sweep tests all 9 settings T=.6/.8/.9, N=1/3/5 using recorded raw prediction/confidence, selects minimal sum of FA/FR rates then FA rate then delay. Use the actual selected T/N (examples below are **placeholders**: replace 0.8 and 3 if different) for eval and camera:
```
python src/edge.py video --dataset vnts --source eval.mp4 --role eval --threshold 0.8 --consecutive 3 --record
python src/edge.py events --dataset vnts --role eval --annotations eval_events.csv
python src/edge.py video --dataset vnts --source 0 --role camera --seconds 300 --threshold 0.8 --consecutive 3
python src/edge.py plots
```
For a local desktop add `--display`, press q to stop. Camera 5 min if stable, actual duration recorded; no invented thermal data. For video, `--record` creates AVI overlay; encoding time is excluded from per-stage latency but included in wall FPS. Log contains actual stage timing; no sensor delay before cap.read. To repeat for GTSRB, use `--dataset gtsrb` and separate label annotations/clip. Rule resets streak for low confidence or class change; UNKNOWN until N consecutive high-confidence same class. Softmax cannot guarantee OOD detection: recommend explicit background/unknown class, independent detector/OOD threshold, diverse negative examples and evaluation. Do not adjust locked settings using eval clip.

## F. Submit outputs and Lab6 (BT6)
On Pi:
```
python src/edge.py plots
zip -r Lab05_results.zip outputs src host README.md requirements-edge.txt events_template.csv
```
If `zip` is unavailable: `python -m zipfile -c Lab05_results.zip outputs src host README.md requirements-edge.txt events_template.csv`.
On laptop PowerShell: `scp YOUR_PI_USER@YOUR_PI_IP:~/Lab05/Lab05_results.zip .`
Keep source portable ZIP, notebook with outputs, laptop logs, actual dev/eval video and annotation CSVs (copy them separately; do not accidentally submit unrelated personal footage). `outputs/edge/lab6/` includes selected graph, contract, 32 golden tensors/logits and images, selection metadata; not a ready MCU binary. Discuss MCU optimization (smaller architecture, full integer quantization, static memory analysis, supported ops, representative calibration), and exchange actual Pi/Nano results with another team if available rather than inventing Nano results. Include at least 10 actual classification errors (or all if fewer) from error CSV, inspecting corresponding images in bundles. Explain possible confusion based on images, not assumed causes.

## Important limitations
The lab's model is classification of a crop, not detection. Host Kaggle metrics and Pi metrics must be separately labeled. Benchmark includes full splits; no artificial edge results generated. If no webcam, recorded video is a valid input for the demo, but note that physical camera/5-minute thermal evaluation is incomplete unless actually performed. Actual device power mode, cooling, OS and camera type should be filled into the report. The GTSRB validation split is reconstructed from the actual Lab04 torchvision sampling protocol; Lab04 did not save exact GTSRB sample IDs. If dataset ordering/version differs, exact split identity cannot be assured; use the same torchvision data version/order. For Netron, open each graph manually and compare contract.json; this script records graph operators/opset/shape programmatically. No need to retrain or export new graphs.
