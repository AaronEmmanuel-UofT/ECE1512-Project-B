# Project B submission and review checklist

Prepared for Aaron Emmanuel and George Mikhaiel.

- Report: `report/Project_B_Report.pdf` (IEEE format); editable Word and LaTeX also supplied.
- Repository: https://github.com/AaronEmmanuel-UofT/ECE1512-Project-B
- Repository is private. Grant course graders access before submission; an inaccessible private URL does not satisfy delivery.
- Submit one group PDF on Quercus by December 9, 2026 at 5:00 p.m. Toronto time, per supplied rubric. No Quercus submission has been made.
- Review author names and agree on final content as a group.
- This study uses the instructor-provided simplified RDVQ architecture. It is not a full reproduction of the published system. The rubric's reproduction wording remains a scope risk; this report explains the distinction rather than claiming equivalence.
- Lecture materials mention a presentation. Timing and format are not specified in the supplied rubric; check course announcements.
- Dataset image bytes are omitted from this portable package (approximately 2.1 GB). Use `download_dataset.py`, then `prepare_dataset.py`; source URL, SHA256 and all split manifests are included.
- Selected checkpoints, fitted context tables, all six measured ablations, CSV metrics, saved bitstreams and decoded figures are included. Last-epoch optimizer checkpoints and exploratory pilots are omitted.

Run `python verify.py` after installing requirements. See README for training, evaluation and notebook instructions. The existing full dataset and environment remain in Aaron's PyCharm project.
