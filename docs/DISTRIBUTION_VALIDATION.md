# Validation of the installers

Proposed version 0.3.0-beta.1. Nothing was published: no tag, no release. The packages are artifacts of GitHub Actions.

## How to build without publishing

*Actions → release → Run workflow*, with `publish` left unticked, or

    gh workflow run release.yml --ref <branch> -f channel=beta -f version=0.3.0-beta.1 -f publish=false

The jobs are `tests`, `manual` (HTML and PDF, English and Spanish, with all the checks of the manual), `build-linux` and `build-windows`. The job `publish-release` runs only for a `v*` tag or with `publish` ticked, and it is the only one with permission to write. The version is written into the copy that is built, not into the branch. *(From 0.3.0-beta.1 on, `publish` leaves a draft and a tag starts nothing: see [build_all.md](../build_all.md).)*

## The self-test

    HMFit --self-test report.json

The packaged program opens its real window and does eleven steps: start; find the manual; import and fit an NMR titration; draw; write the workbook with its commit in *Run_Info*; fit UV-Vis spectra, a pKa and a rate constant; open the workbook again and repeat the fit; use several processes; close. The expected constants are those of tutorials 1, 3, 7 and 10. It writes the report after every step and ends with code 0 or 1. The workflow runs it on the AppImage, the Flatpak (inside its sandbox), the portable program and the program installed by the Windows installer.

It cannot see: how the window looks, native file dialogs, opening a browser, the updater, or the warnings of Windows. Those are in the checklists below.

## Results

Commit `b974120`, which contains the complete manual and the corrections of units and texts, [run 50992832665](https://github.com/PJGV333/GUI_HM_fit/actions/runs/50992832665): the test suite and the four packages succeed. No release or tag was created. An earlier run (50979046030, commit `75f8e2e`) gave the same constants within 2 parts in 10⁸.

| Package | Size (MB) | Self-test | Python | SHA-256 |
|---|---|---|---|---|
| AppImage | 196.1 | 11 of 11 | 3.11.18 | `62e12b2cd9ca05a2eca3d61ba23447e8605013ec726bed31aced6d3402baa168` |
| Flatpak | 276.7 | 11 of 11 | 3.13.18 | `c6545f44e2bdad4131101d51ae3aa9990e63c0f4204cee2b0f7c1ed2f4862601` |
| Windows, portable | 161.4 | 11 of 11 | 3.11.9 | `13bbd1163ac29a8504f699f1c42eafcc2358fc1fe37092286ba030b2570db2ec` |
| Windows, installer | 101.7 | 11 of 11 | 3.11.9 | `6ea247e0f409bc673aa1520a0fd4bd6891220da8ac1808d5ebbc06a8f70dc4d4` |

| Constant | Linux | Windows |
|---|---|---|
| NMR, log K | 2.467043882 | 2.467043887 |
| UV-Vis, log K | 3.580212144 | 3.580212144 |
| pKa | 6.799873962 | 6.799873962 |
| Kinetics, k | 0.415896725 | 0.415896731 |

The self-test found two defects that a successful build had hidden, both corrected:

- the AppImage did not contain `libxcb-icccm`, `libxcb-keysyms` and `libxcb-shape`, so its window did not open on a computer without them. The script now stops if one is missing;
- with the KDE 6.11 runtime, pip tried to replace a package of the read-only runtime.

A later build has other checksums: the packages are not reproducible byte by byte.

## Audit

| Subject | Before | Now |
|---|---|---|
| Versions of the libraries | AppImage and Flatpak took the newest ones | all four packages use `constraints.txt`; PyInstaller 6.22.3 fixed |
| Manual | in no package | in all; copied from the same artifact, built from the same commit. Also offered as separate files: PDF in English and Spanish, and the web pages |
| Identification | version only | version and commit, in *Run_Info* |
| Flatpak runtime | KDE 6.7, out of support on Flathub | KDE 6.11 |
| Licences | `LICENSE` and `THIRD_PARTY_LICENSES.md` in every package | same; MathJax, Furo and Sphinx added |
| Publication | every manual run could publish | only a tag or `publish` ticked |
| Checksums | none | `SHA256SUMS-linux.txt`, `SHA256SUMS-windows.txt` |

Not changed, for the owner to decide:

- **Flatpak permissions.** `--filesystem=home` gives access to all the personal files; the reason is in [build_all.md](../build_all.md#permissions-of-the-flatpak). The permission to run commands outside the sandbox was removed before 0.3.0-beta.1.
- **Unsigned files.** Windows shows a warning for an unknown publisher. A certificate is needed.
- **`appimagetool`** is downloaded from the moving `continuous` release, without a fixed checksum.
- No AppStream file (`metainfo.xml`), which Flathub would require, and no `.ico` for the Windows program.
- `hmfit_crash.log` is written in the folder from which the program is started, which may not be writable.
- macOS is neither built nor tested.

## Manual checklist: Windows 10 or 11 (15 minutes)

1. Compare the SHA-256: `Get-FileHash .\<file> -Algorithm SHA256`.
2. Run the installer. Accept the warning of unknown publisher. Is there an entry in the Start menu? (It has a generic icon.)
3. Open HM Fit. Is the window complete at 100 % and at 150 % scaling?
4. *Help → User Manual* and F1: a browser opens, with pictures and equations, without network. *User Manual (PDF)* opens.
5. NMR: load the file of tutorial 3 with *Choose File…* and follow it. log K = 2.4670.
6. *Save results* to a folder with spaces and accents. Open the file in Excel: no repair message.
7. *Import Config* with that file, *Process Data*: same constant.
8. Close while a bootstrap is running. No process stays in the Task Manager.
9. Uninstall. The program folder disappears; your files stay.
10. Portable program: repeat steps 3 to 5 from a USB drive or another folder.

## Manual checklist: Linux (15 minutes)

1. `sha256sum -c SHA256SUMS-linux.txt`.
2. AppImage: `chmod +x`, start with a double click. Note the distribution, the desktop, and X11 or Wayland.
3. Flatpak: `flatpak install --user ./<file>.flatpak`; start from the menu. Is the icon right?
4. In both: *Help → User Manual*, F1 and the PDF. In the Flatpak also with a browser that is itself a Flatpak or a Snap.
5. In both: steps 5 to 8 of the Windows list.
6. Flatpak: open and save a file on another disk, outside the home folder. It is expected to be refused or to need a permission; note what happens.
7. `flatpak uninstall org.hmfit.HMFit`.
