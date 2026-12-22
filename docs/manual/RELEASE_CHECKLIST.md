# Release checklist

Nothing here is done automatically. The authors decide the version, the tag and the publication.

**Before**
- [ ] The blockers of [READINESS_AUDIT.md](READINESS_AUDIT.md) are closed.
- [ ] The six jobs pass on the commit to be released.
- [ ] `CHANGELOG.md`: *Unreleased* becomes the new version, with the changes that alter results first.
- [ ] The version is set with `python scripts/set_version.py --version X.Y.Z`.
- [ ] The manual: all tutorials run again (`tools/tutorials.py`, then `tools/check_results.py`), both editions built **from the same commit as the program**, and `check_translation.py --fresh`, `check_manual.py` and `check_pdf.py --online` without failures. Both PDFs looked at page by page.
- [ ] The limitations in `docs/manual/11-interpretation.md` are current.
- [ ] `python examples/run_examples.py` passes in a clean environment.

**Trial with a beta version**
- [ ] Run the release workflow by hand, with `publish` ticked: it leaves a draft, not a release (see `build_all.md`).
- [ ] Install the AppImage, the Flatpak, the Windows installer and the portable version on machines without Python.
- [ ] In each one: start, run a fit per module, save, reopen the workbook, recompute.
- [ ] Open a project saved with 0.2.0.
- [ ] Check that the licence files are present.
- [ ] Update from the previous version with the built-in updater.

**Release**
- [ ] Publish the draft. GitHub creates the tag `vX.Y.Z` on the tested commit, and the manual appears on the web pages.
- [ ] Release notes: what changes in results, known limitations, defects of earlier versions.
- [ ] Archive the version with a DOI, and add it to the article and to `CITATION.cff`.

**After**
- [ ] Download the published files and repeat one fit.
- [ ] Run the selected validation cases with the released version and store the results with its number.
