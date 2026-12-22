# -*- mode: python ; coding: utf-8 -*-

import os

datas = [('LICENSE', '.'), ('THIRD_PARTY_LICENSES.md', '.')]
if os.path.isfile('docs/manual/_build/html/index.html'):
    datas.append(('docs/manual/_build/html', 'hmfit_manual'))

if os.path.isdir('build/third-party-licenses'):
    datas.append(('build/third-party-licenses', 'third-party-licenses'))

a = Analysis(
    ['hmfit_pyside6_entry.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='hmfit_pyside6',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='hmfit_pyside6',
)
