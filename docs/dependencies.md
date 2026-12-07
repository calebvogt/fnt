# Dependencies

FNT is built on the open-source packages below. The version column gives what FNT requires (from
[`pyproject.toml`](https://github.com/calebvogt/fnt/blob/main/pyproject.toml)); a blank means any current
release. To see the exact versions in your own installation, run `pip list` in the FNT environment. The standalone
builds for each release are made from that release's `pyproject.toml`.

If you publish work that used FNT, please also cite the packages behind the tools you used. A DOI is given where the
package has one.

## Installed with FNT

| Package | Version | What FNT uses it for | Cite |
|---|---|---|---|
| NumPy | ≥1.24 | arrays and numerical work throughout | Harris et al. 2020, [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2) |
| pandas | ≥3.0, <4 | tables and time series throughout | McKinney 2010, [10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a) |
| SciPy | | filtering, smoothing, signal processing, assignment | Virtanen et al. 2020, [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2) |
| Matplotlib | | figures and quality-control plots | Hunter 2007, [10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55) |
| pytz | | time zones | |
| PyQt5 | | the graphical interface | Riverbank Computing |
| pyqtgraph | | fast live plots (UWB preview, MAD, ABMA, fiber photometry) | |
| PyOpenGL | | ABMA's 3D arena view | |
| h5py | | HDF5 files (Mask Tracker masks, MAD data) | |
| openpyxl | | Excel input (RFID reader exports, animal metadata) | |
| Pillow | | images | |
| soundfile | | reading and writing audio (built on libsndfile) | |
| sounddevice | | audio playback in the audio tools | |
| OpenCV (opencv-python) | | video reading and writing, image processing, background subtraction | Bradski 2000, *Dr. Dobb's Journal of Software Tools* |
| scikit-learn | | call classification (random forest); picking varied frames to label in Mask Tracker | Pedregosa et al. 2011, *J Mach Learn Res* 12:2825 |
| joblib | | saving classifiers | |
| PyTorch (torch) | ≥2.5.1 | deep learning (MAD, Mask Tracker) | Paszke et al. 2019, [10.48550/arXiv.1912.01703](https://doi.org/10.48550/arXiv.1912.01703) |
| segmentation-models-pytorch | ≥0.3.4 | MAD's U-Net family of models | Iakubovskii 2019, [github.com/qubvel-org/segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) |
| Ultralytics YOLO | ≥8.3.0 | YOLO segmentation (Mask Tracker, MAD) | Jocher, Qiu and Chaurasia, [10.5281/zenodo.10983460](https://doi.org/10.5281/zenodo.10983460) |
| SAHI | ≥0.11.18 | sliced inference for YOLO (installed, not used by the current tools) | Akyon et al. 2022, [10.1109/ICIP46576.2022.9897990](https://doi.org/10.1109/ICIP46576.2022.9897990) |
| SAM 2 (sam-2) | from GitHub | click-to-mask annotation (Mask Tracker, MAD) | Ravi et al. 2024, [10.48550/arXiv.2408.00714](https://doi.org/10.48550/arXiv.2408.00714) |
| EasyOCR | | reading timestamps burnt into video | JaidedAI, [github.com/JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| pySerial | | USB serial link to FED3 devices | |
| PyYAML | | FED3 protocol files | |
| python-igraph | ≥0.11 | social networks (RFID) | Csárdi and Nepusz 2006, *InterJournal Complex Systems* 1695 |

FNT also needs [FFmpeg](https://ffmpeg.org) on the system PATH for all video work. It is installed separately (see
[Installation](installation.md)).

## Optional extras

Installed with `pip install -e ".[name]"`.

| Extra | Packages | For |
|---|---|---|
| `imaging` | aicspylibczi ≥3.1.1, aicsimageio, fsspec, scikit-image | Zeiss CZI microscopy (scikit-image is also used for Mask Tracker's midline keypoints) |
| `tracking` | torchvision ≥0.20.1, pycocotools ≥2.0.6 | Mask Tracker's Mask R-CNN models and COCO annotation files |
| `brainmap` | PyQtWebEngine | showing the ABMA brain map inside FNT |
| `assistant` | llama-cpp-python ≥0.3.16, mlx-lm (Apple Silicon), huggingface_hub, jinja2, requests | FNT-AI, the offline assistant |
| `dev` | pytest ≥8.0 | the test suites |
