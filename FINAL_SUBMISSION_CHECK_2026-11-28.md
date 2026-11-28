# Final submission review — November 28, 2026

Sources checked: Project_B_Grading_Rubric.pdf (all 3 pages), all four supplied Lecture11_ProjectB PDF copies (17 pages each), the final seven-page report, completed notebooks/code, saved experiment outputs, and live GitHub repository metadata.

## Upload and access

1. Quercus: submit report/Project_B_Report.pdf, one IEEE-style PDF per group. The rubric gives no page limit.
2. GitHub: https://github.com/AaronEmmanuel-UofT/ECE1512-Project-B. Code, completed notebooks, figures, selected models, manifests, configurations, metrics and reproducibility checklist are provided.
3. The repository is private and only AaronEmmanuel-UofT is currently listed as a collaborator. Grant the actual graders access before submitting. No access invitations were sent during this review.
4. Dataset bytes are obtained from the public source through download_dataset.py and prepare_dataset.py. URL, archive SHA256 and exact splits are supplied. The rubric requests data/auxiliary material; ensure graders can retrieve that source, or provide a separate accessible dataset copy if required by Quercus instructions. The 17 MB ZIP does not contain the 2.1 GB dataset.
5. The ZIP is an optional supplementary upload if Quercus accepts or requests it. It does not replace the required GitHub delivery. Word and LaTeX are editable source, not required separate report uploads.
6. Deadline in the supplied rubric: December 9, 2026, 5:00 PM EST; late submissions are not accepted. This review did not submit anything on Quercus.
7. The lecture also names a presentation. Its final logistics are not defined by this rubric; check the current course announcement separately.

## Rubric coverage

- Introduction/literature, 20 points: JPEG quality and artifacts, unchanged restoration bitrate, learned codec components, four specified papers, motivations and limitations are covered.
- Restoration, 20 points: model/loss/metrics, all five required qualities (10,15,20,25,30), held-out quantitative results and qualitative discussion are covered.
- Compression, 30 points: encoder/decoder/codebook/indices, mathematical implemented loss, soft/hard training and evaluation distinctions are covered. IMPORTANT: this is the supplied simplified course codec, not the full published RDVQ. Lecture slide 13 supports simplification, but the rubric explicitly says reproduce RDVQ. Full compliance with that wording cannot be guaranteed.
- Evaluation/ablations, 30 points: same-image JPEG comparison, measured full-file BPP, PSNR/SSIM, controlled codebook and rate-weight studies, full/zoomed plots, decoded examples and limitations are covered.

## Verification and correction

- All implementation correctness checks pass, including independent metric checks, quantization gradients, arithmetic coding, odd-image decoding and mismatched-decoder rejection.
- All six saved DNN metric summaries agree with their 256 per-image rows; JPEG reference image order and metrics agree across all six configurations.
- ZIP integrity and packaged SHA256 checks pass. The report has seven pages, the correct authors, a functioning repository hyperlink, and no unresolved template markers.
- Fixed manifest portability: relative saved image paths now work after relocating the project, while seed/path validation and original manifest provenance are preserved. Tested relocation, unchanged manifest bytes, wrong-seed rejection and path-traversal rejection. No experiment was retrained or measured result changed.
- Corrected portable-package instructions that implied the dataset, environment and PyCharm run configurations were bundled.

Review status: report and technical artifacts checked; repository grader access remains an action item, and the simplified-RDVQ scope remains a disclosed grading risk.
