# Readiness audit for a stable version

> **22 December 2026, before 0.3.0-beta.1.** Closed since this audit: the packages are built and tested by the release workflow, carry the full licence texts, and the Flatpak cannot run commands outside its sandbox. Open: signature of the Windows files, tests on more computers, macOS.

21 December 2026. *Blocker*: solve before publishing. *Important*: solve or state in the release notes. *Minor*: can wait.

## Pending

| Level | Finding | Action |
|---|---|---|
| **Blocker** | The installers have not been built from the current code. Only the PyInstaller stage was tested, on Linux (see *Checked*). The AppImage, the Flatpak and the Windows packages are built in the release workflow | Build them with a manual run on a beta version, install each one on a clean machine and run a fit in each module |
| **Blocker** | Nobody has used the current interface on Windows by hand. The Windows jobs do not test it | Follow `docs/MANUAL_VALIDATION_PROTOCOL.md` on Windows |
| **Important** | The packages list the third-party licences but do not carry the full text of each one, which the BSD and MIT licences ask for in binary copies | Collect the texts, for example with `--copy-metadata` in PyInstaller, before the release |
| **Important** | The source checkout does not record its commit in the results | Consider adding it to `Run_Info` |
| **Important** | `docs/KNOWN_ISSUES_v0.2.0.md` is an unpublished draft, and 0.2.0 users do not know its defects | Publish it with the release notes |
| **Important** | The Flatpak asks for the whole home folder and for permission to run commands outside its sandbox (`org.freedesktop.Flatpak`), installs without `constraints.txt` and uses the KDE 6.7 runtime. The local AppImage script does not use `constraints.txt` either | Check that the runtime is still supported, whether those permissions are needed, and install the tested versions |
| Minor | `IDEA.md`, `hmfit_confignmrT2.json` at the root and `nmr_processor_prev.py` (used by one test) are not part of the product | Move or remove them after review |
| Minor | macOS is not built or tested | State it |

## Fixed in this branch

- `hmfit_gui_qt/version.py` said `0.1.0-beta.1`. The authors chose `0.3.0-beta.1`, and the program, the manual and the installers use it.
- The packages did not include the text of the licence, which the GPL requires. `LICENSE` and `THIRD_PARTY_LICENSES.md` are now copied into the AppImage, the Flatpak and the Windows builds. This was checked in the PyInstaller stage on Linux only.

## Checked

| Item | Result |
|---|---|
| Clean installation | Python 3.11.15 and 3.13.14 on Linux, from an exported copy of the repository and `constraints.txt`: 19 packages, 0.9 GB |
| Start without a network | The window opens in 3 to 4 s in an isolated network namespace. The update check fails silently |
| Packaged program (Linux, Python 3.11, PyInstaller 6.22.3) | Built in 25 s, 410 MB as a folder. It starts and stays open without a network, and contains the licence files. No fit was run in it |
| Data sent | Only the request for the list of releases to GitHub when the program starts |
| Versions of Python | 3.11 and 3.14 in continuous integration |
| Dependencies | The seven direct ones are used. `odfpy` and `pytest` are only for tests |
| Licences | HM Fit is GPL-3.0. The dependencies have compatible licences (see `THIRD_PARTY_LICENSES.md`) |
| Older results | Covered by tests: workbooks with a project reopen, those without one are refused with the missing parts listed |
| Errors in input files | Covered by tests: invalid integers, missing sheets, ambiguous assignments, altered project blocks |
| Reproducibility | Covered by tests: save, delete the data, reopen, recompute |
| Accessibility | Reviewed with captures at 1366×768 and 1920×1080, 12 pt, light and dark. Keyboard order and screen readers have not been examined |

No change of design or framework is needed for a stable version.
