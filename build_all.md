# HM Fit release and updater guide

## GitHub release flow

The main release pipeline now lives in [`.github/workflows/release.yml`](.github/workflows/release.yml).

It is started by hand, *Actions → release → Run workflow*, with a `channel` (`stable` or `beta`) and a `version`. A `beta` version has a suffix such as `-beta.1`; a `stable` one has none.

1. **Trial.** With `publish` unticked it tests the code, builds the four packages and both manuals, runs the self-test of each package, and leaves everything as artifacts of the run.
2. **Before a release**, in a pull request: `VERSION` in `hmfit_gui_qt/version.py`, `CITATION.cff` (version and date), `CHANGELOG.md`, both README files, and the notes in `docs/releases/v<version>.md`.
3. **Draft.** With `publish` ticked the same run leaves a *draft* release with the tested files, the manuals, the tutorial data and `SHA256SUMS.txt`. Nobody sees it yet and there is no tag. It refuses a version that is already published.
4. **Publication.** Review the draft and press *Publish*, or run `gh release edit v<version> --draft=false`. GitHub creates the tag on the commit that was built. The packages are not built again: users receive the files that were tested.
5. **Web pages.** The publication starts [`manual-pages.yml`](.github/workflows/manual-pages.yml), which puts the manual of every published version at <https://pjgv333.github.io/GUI_HM_fit/>, each one in its own folder. It takes them from `HMFit_Documentation_<version>.zip` of each release, so the older versions do not change. GitHub Pages admits 1 GB, about ten versions.

Published files are never replaced. A correction is a new version.

## In-app updater behavior

The updater uses `PJGV333/GUI_HM_fit` by default. No environment variables are required for normal use.

*Help → Update channel…*:

- `Stable`: only final releases
- `Beta`: includes prereleases. A copy whose version is a prerelease starts in this channel

Update behavior depends on the installed format:

- Windows installed build: downloads the installer and launches it
- Windows portable build: downloads the new portable `.exe` and can replace the current executable
- AppImage: downloads the new AppImage, replaces the current file and relaunches HM Fit
- Flatpak: opens the page of the release and shows the command to install the file. It has no permission to run programs outside its sandbox

## Permissions of the Flatpak

| Permission | Reason |
|---|---|
| `--socket=wayland`, `--socket=fallback-x11`, `--share=ipc` | the window |
| `--device=dri` | graphics acceleration of Qt |
| `--share=network` | the update check of the *Help* menu; nothing else uses the network |
| `--filesystem=home` | a saved project finds its data file by its path, and the results are written beside the data. File-choosing portals would hide those paths |

It has no access to the system bus, to the rest of the disk, or to other programs. `org.freedesktop.Flatpak` (commands outside the sandbox) and `org.freedesktop.FileManager1` were removed in 0.3.0-beta.1.

## Local builds

### Common prerequisites

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements_qt.txt pyinstaller
```

### Windows

- Inno Setup 6 (`iscc.exe` available in `PATH`)

Portable + installer:

```powershell
./build_windows.ps1 -Target All -PortableOneFile
```

Outputs:

- `dist\hmfit_pyside6_portable.exe`
- `dist\installer\hmfit_setup.exe`

### Linux AppImage

```bash
chmod +x scripts/build_hmfit_pyside6_appimage.sh packaging/linux/appimage/AppRun
./scripts/build_hmfit_pyside6_appimage.sh --source . --out ./dist_appimage
```

### Linux Flatpak

Install the SDK/runtime once:

```bash
flatpak install --user -y flathub org.kde.Platform//6.11 org.kde.Sdk//6.11
```

Build a bundle for the selected channel branch:

```bash
python3 scripts/build_hmfit_flatpak.py --source . --branch stable --dest ./dist/org.hmfit.HMFit.flatpak
```

or:

```bash
python3 scripts/build_hmfit_flatpak.py --source . --branch beta --dest ./dist/org.hmfit.HMFit-beta.flatpak
```

The Flatpak build script:

- verifies the KDE SDK is installed
- downloads wheels inside the Flatpak SDK sandbox
- builds the Flatpak offline
- exports the requested branch
- creates a `.flatpak` bundle ready to install with `flatpak install --or-update --bundle`
