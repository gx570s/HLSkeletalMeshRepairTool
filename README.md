# Hogwarts Legacy Skeletal Mesh Repair Tool

A skeletal mesh is a 3D model that moves with a character's bones, such as a robe that bends at the elbows, a wand that moves with a hand, a broom you can fly on, a head/face that shows expressions, etc.

This tool updates old-format skeletal mesh mods for the post-2025 game update. It scans subfolders, verifies conversions and **replaces files in place**.

## Download and extract the ZIP

1. On this GitHub page, select **Code > Download ZIP**.
2. In File Explorer, right-click the downloaded ZIP, select **Extract All**, then **Extract**. Open the extracted folders until you see the batch launcher and the folder beside it.
3. Show file extensions so you can see endings like `.py` and `.bat`: On Windows 11, select **View > Show > File name extensions**. On Windows 10, tick **View > File name extensions**.

**Extracted file structure**

```text
Extracted folder\
├── README.md
├── SkeletalMeshRepairTool.bat
└── SkeletalMeshRepairTool\
    ├── migrate_mods.py
    ├── seven other Python files
    └── .gitignore
```

## Back up your mods and install the tool

1. Close Hogwarts Legacy. In your Steam Library, right-click **Hogwarts Legacy** and select **Manage > Browse local files**.
2. Open folder `Phoenix\Content\Paks\~mods` and check that it contains the mods you want to repair. (Avoid `!` in the game path, folder names and filenames because the batch launcher can misread it.)
3. **Before executing the repair tool, copy the entire `~mods` folder outside the game folder**, for example to the Documents folder. Check that the copy contains all files and subfolders. Keep it until you've tested your mods.
4. Open the original `~mods` folder (inside `Paks`). Copy the three extracted SkeletalMeshRepairTool items shown above directly into it. Leave the outer download folder behind.
5. Inside `~mods`, if the `MANIFEST` folder doesn't exist, press **Ctrl+Shift+N**, type `MANIFEST` and press **Enter** to create it.
6. Inside `MANIFEST`, if the `UEcastoc` and `deserialise` sub-folders don't exist, create them.
7. Follow the tool's Nexus Mods **Description** page to obtain `oo2core_9_win64.dll`. Copy it to `~mods\MANIFEST\UEcastoc\oo2core_9_win64.dll`.

**You should now see the following:**

```text
Phoenix\Content\Paks\~mods\
├── Your existing mods and subfolders
├── README.md
├── SkeletalMeshRepairTool.bat
├── SkeletalMeshRepairTool\
│   └── migrate_mods.py (plus the other py files shown above)
└── MANIFEST\
    ├── UEcastoc\
    │   └── oo2core_9_win64.dll
    └── deserialise\
```

## Install Python and open PowerShell

1. If you need Python, go to [Python for Windows](https://www.python.org/downloads/windows/) and choose **Windows installer (64-bit)** for the latest Python 3.13 release. We recommend Python 3.13 for new users because it still receives support. Direct repair (option A) was verified with Python 3.13.15 and 3.10.11. Python 3.10 has reached end of life.
2. Run the installer, tick **Add python.exe to PATH** and select **Install Now**.
3. Return to the game's `~mods` folder in File Explorer. Click the address bar, type `powershell` and press **Enter**.
4. Check that the PowerShell prompt ends in `\~mods>`. Stay in this folder for every command so the launcher can find its files.
5. Type `python --version` and press **Enter**. Check that it prints a Python 3 version before continuing.

## Executing the repair tool

**Choose option A or B to execute the repair tool.** Copy one command at a time, press **Enter** and wait for the PowerShell prompt to return. Stop if a command fails.

### A. Run directly with Python

1. Check your manual backup. This option creates **no backup** and needs no extra Python packages.
2. Run this entire command as one line.

```powershell
python SkeletalMeshRepairTool\migrate_mods.py "$PWD" -o "$PWD" --skip-unchanged --oodle-dll "MANIFEST\UEcastoc" --report-json "$PWD\MANIFEST\deserialise\repair_report.json" -q
```

3. Continue to **Check the result** below.

### B. Build the executable and run the batch launcher

1. Install PyInstaller, a program that turns Python files into a Windows program. The build was verified with Python 3.10.11 and PyInstaller 6.22.3.

```powershell
python -m pip install PyInstaller
```

2. Stay in `~mods` and paste the entire line below. PyInstaller keeps its build files and `repair_mods.spec` inside `SkeletalMeshRepairTool`.

```powershell
python -m PyInstaller --onefile --console --name repair_mods --distpath .\MANIFEST\deserialise --workpath .\SkeletalMeshRepairTool\build --specpath .\SkeletalMeshRepairTool .\SkeletalMeshRepairTool\migrate_mods.py
```

3. Check that `MANIFEST\deserialise\repair_mods.exe` now exists. The ZIP contains no executable. It appears only after a successful build.
4. Check your manual backup. Only the launcher makes extra `.bak` copies in `MANIFEST\deserialise\backup_YYYYMMDD_HHmmss`. It copies only `.utoc`, `.ucas`, `.pak`, `.uasset` and `.ubulk` files. It puts them all in one folder, so files with the same name can overwrite each other. It skips any path containing `MANIFEST` in any mix of upper and lower case. It never checks whether copies succeeded, even when it prints a success message.
5. Run the launcher from the same `~mods` PowerShell window, or double-click `SkeletalMeshRepairTool.bat` in Windows Explorer.

```powershell
.\SkeletalMeshRepairTool.bat
```

6. Read the launcher messages and press a key when prompted to return to PowerShell.

## OPTIONAL: Detailed check of the result

1. Immediately after A or B, type `$LASTEXITCODE` in the same PowerShell window and press **Enter**. A result of `0` means the command finished without reporting an error. Any other number means something went wrong. Read the messages above it.
2. In File Explorer, open `~mods\MANIFEST\deserialise\repair_report.json` with Notepad. Check **Date modified** to make sure it's from this run. An early error can leave an old report or no report.
3. Check `input_path` and the totals `scanned`, `migrated`, `unchanged`, `skipped` and `failed`. Look for `failed` equal to `0` and an empty `errors` list. A successful run can still migrate zero files.
4. Look in `records` for each file's `source` and `status`. For failures, find the affected `source`, `error_type` and `error` in `errors`.

## Restore your original mods

1. Close the game.
2. Move the current `~mods` folder outside `Paks` to a separate location away from your backup.
3. Copy the complete manual backup back into `Phoenix\Content\Paks` under the name `~mods`. Check that your original subfolders are back.

## What the repair command means

Both options use the same repair settings.

| Argument | Meaning |
| --- | --- |
| `"$PWD"` | PowerShell supplies the current folder, here `~mods`, as the input. Quotes keep paths with spaces together. |
| `-o "$PWD"` | Writes results to that same folder, replacing the originals. |
| `--skip-unchanged` | Skips copying containers with no mesh changes. |
| `--oodle-dll` | Points to the folder containing the Oodle DLL, here `MANIFEST\UEcastoc`. |
| `--report-json` | Sets the path and filename for the results report. |
| `-q` | Quiet mode hides normal repair progress. Errors and the launcher's own messages still appear. |
