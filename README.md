# Reference-based PCB defect detection

EECE 5639 Computer Vision · Group 7 · Drashti Panchal, Ganavi Manjaiah, Achyuth Ram Katragadda, and Samuel Ying

This project detects and classifies six types of bare-board defects from aligned template/test images. It also measures how detection and classification hold up under controlled noise, blur and misalignment. The classical pipeline runs on a CPU. A two-channel CNN comparison is available as extra credit.

## Setup

From this directory, with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pcb download
```

On macOS or Linux, use `python3.12 -m venv .venv` and `./.venv/bin/python` in the commands below. The download uses the public [DeepPCB source repository](https://github.com/tangsanli5201/DeepPCB). Its data is for research use. You can also pass `--data PATH` to use an existing copy of its `PCBData` folder. Keep dataset copies and generated runs out of Git.

## Run the project

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pcb ground-truth
.\.venv\Scripts\python.exe -m pcb study --smoke --output runs/preview
.\.venv\Scripts\python.exe -m pcb study --workers 8 --output runs/final
```

The smoke run uses a small validation subset. The full study selects settings on the official training partition, then evaluates the complete 500-pair test split. It writes `report.md`, metrics and registration outcomes as CSV, figures as PNG, the selected settings and seeds as JSON, and failure overlays with a case review. Use `--help` for arguments. The study prints one line per condition and updates `conditions.csv` during the run.

To inspect a board pair with the fitted settings:

```powershell
$pair = 'data/DeepPCB-master/PCBData/group00041/00041/00041000'
.\.venv\Scripts\python.exe -m pcb detect --template "${pair}_temp.jpg" --test "${pair}_test.jpg" --run-settings runs/final
```

The detector saves an overlay and JSON with class, score, and XYXY bounds in the template coordinate frame. DeepPCB uses dark copper. For external masks with light copper, pass `--white-copper` with the topology rules.

## Experiment design

| Milestone | Implementation |
|---|---|
| Week 1 | Official manifests and labels, ground-truth overlays, absolute difference, Otsu threshold, opening, connected components, and one-to-one IoU evaluation. |
| Week 2 | Phase correlation, ECC refinement, filter and difference comparisons, tuned component filtering and box padding, six topology rules, and an RBF SVM fallback chosen by validation accuracy. |
| Week 3 | Seeded synthetic condition sweeps and moderate-condition stage ablations. Gaussian noise extends beyond σ = 40. Salt-and-pepper noise, interpolated sub-pixel shifts and a blurred reference are separate conditions. |
| Week 4 | Final holdout metrics, per-class precision and recall, mAP@0.50, confidence intervals, confusion matrix, breakdown levels, example overlays, and runtime. |

The two fractional-shift sweeps share the same perturbed test images and use either the clean template or a template blurred at σ = 0.6 pixels. F1 retention is relative to the fully clean pair. The first sampled condition below 80% retention is the breakdown level. Bootstrap confidence intervals resample the same pair indices across both conditions. All tuning, including the optional classifier, stays within the 1,000-pair training partition.

IoU is intersection over union. The classical study measures localization F1 at IoU ≥ 0.50 and matched classification accuracy separately. Class-aware F1 and mAP also require the right label. The original DeepPCB publication used IoU > 0.33 for its reported benchmark.

## Optional CNN comparison

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
.\.venv\Scripts\python.exe -m pcb cnn --classical runs/final --output runs/cnn --workers 6
```

The CNN receives two-channel template and registered-test crops of the same classical candidate boxes. It learns six defect types plus background from clean training data, then uses the same holdout pairs and degradations as the classical method. The output includes a threshold calibration record, model weights, and side-by-side condition and class metrics.

## References

- [DeepPCB dataset and evaluation](https://github.com/tangsanli5201/DeepPCB) and [original paper](https://arxiv.org/abs/1902.06197), Tang et al.
- [Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization](https://doi.org/10.1109/TPAMI.2008.113), Evangelidis and Psarakis.
- [A Threshold Selection Method from Gray-Level Histograms](https://doi.org/10.1109/TSMC.1979.4310076), Otsu.
