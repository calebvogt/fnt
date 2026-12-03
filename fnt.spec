# -*- mode: python ; coding: utf-8 -*-
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

hiddenimports = []
hiddenimports += collect_submodules('ultralytics')
hiddenimports += collect_submodules('sam2')
hiddenimports += collect_submodules('torch')
hiddenimports += collect_submodules('torchvision')
hiddenimports += collect_submodules('segmentation_models_pytorch')
hiddenimports += ['scipy.special.cython_special', 'sklearn.utils._typedefs']
# The tool windows are opened by module name (fnt.tool_launcher.TOOL_REGISTRY ->
# importlib in fnt.tool_host), and usv_detector exports lazily by name, so
# PyInstaller never sees them imported. Bundle every fnt module; without this
# v0.1.15 shipped without CAD, MAD, Compress WAVs and most other tools ("No
# module named ..." when their button is clicked).
hiddenimports += collect_submodules('fnt')

datas = []
datas += [('icons', 'icons')]
datas += [('fnt/fed3/ui/fed3.svg', 'fnt/fed3/ui')]
# ABMA's learned brains are data files read from beside the package
datas += [('fnt/abma/brains/*.npz', 'fnt/abma/brains')]
# FNT-AI: its model list, eval set and the knowledge pack built just before (build.yml)
datas += [('fnt/assistant/models.toml', 'fnt/assistant'), ('fnt/assistant/evals/*.toml', 'fnt/assistant/evals')]
if os.path.exists('fnt/assistant/pack/knowledge.json'):
    datas += [('fnt/assistant/pack/knowledge.json', 'fnt/assistant/pack')]
datas += collect_data_files('ultralytics')
datas += collect_data_files('sam2')
datas += collect_data_files('segmentation_models_pytorch')
datas += copy_metadata('fnt')

a = Analysis(
    ['fnt/gui_pyqt.py'],
    pathex=['.'],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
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
    name='fnt',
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
    icon=['icons/fnt_icon.ico'],
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='fnt',
)
