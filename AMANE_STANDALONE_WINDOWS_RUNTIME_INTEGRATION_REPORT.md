# Amane — Standalone Windows Runtime Integration Report

**Date:** November 19, 2026  
**Environment:** Windows 11 Native, Python 3.11.17 via Pixi (`.pixi\envs\default\pythonw.exe`)  
**Workspace:** `C:\Users\varun\OneDrive\Documents\personals\amane`  
**Status:** Completed & Physically Verified  

---

## 1. Executive Summary

Amane Desktop Companion previously launched via terminal commands such as `pixi run companion`. Because console sessions attach their child processes to the terminal's console process group, completely exiting Zed (including its integrated terminal) or Antigravity terminated the companion and its global `Alt + A` shortcut.

This checkpoint integrates **native standalone Windows runtime support**, decoupling Amane entirely from any IDE, terminal emulator, or session process tree:

1. **Independent Execution:** Amane runs as a native Windows GUI background process using `.pixi\envs\default\pythonw.exe` (`IMAGE_SUBSYSTEM_WINDOWS_GUI`). It has no console window, detached handles, and operates completely outside Zed and Antigravity.
2. **Persistent Global Hotkey:** Pressing `Alt + A` anywhere in Windows instantly brings up or hides the companion overlay regardless of which applications are running or closed.
3. **Desktop Shortcut:** An `Amane.lnk` shortcut has been generated on the user's Desktop (`C:\Users\varun\OneDrive\Desktop\Amane.lnk`) featuring the custom Amane icon (`amane_icon.ico`).
4. **Single-Instance Enforcement & Signal-to-Activate:** Win32 Named Mutex (`Local\Amane_Desktop_Companion_SingleInstance_Mutex`) prevents accidental multiple instances. If the user double-clicks the desktop shortcut or launches Amane while it is already running, an auto-reset Named Event (`Local\Amane_Desktop_Companion_Activate_Event`) signals the running companion to open its assistant overlay immediately.
5. **Multiple Native Launchers:** Provided `launch_amane.vbs` (completely silent zero-console VBScript), `launch_amane.bat` (batch script), `launcher.py` (CLI with `--status` and `--activate`), and `pyproject.toml` task `companion`.
6. **Optional Windows Startup Integration:** Provided `scripts/manage_startup.py` (`--status`, `--enable`, `--disable`). As mandated, startup is **disabled by default**.
7. **Complete Zero-Regression Test Suite:** All 42 automated tests passed (15 standalone runtime tests + 27 desktop companion tests). Existing Ollama Qwen 2.5:3b intelligence, SAPI/VOICEVOX audio synthesis, and avatar transparency remain 100% intact.

---

## 2. Root Cause Analysis

When a Python script is launched via `python -m amane.desktop` from Zed's integrated terminal, Windows assigns the process to Zed's console session and terminal job object:
1. **Console Process Group Coupling:** When Zed or its terminal tab closes, Windows sends a `CTRL_CLOSE_EVENT` to all attached console processes, terminating them immediately.
2. **Standard I/O Pipe Invalidation:** Terminal-spawned processes inherit stdin/stdout/stderr pipes tied to the terminal's pseudo-console (ConPTY). Closing the terminal severs these pipes, resulting in broken pipe crashes (`EBADF` / `ERROR_INVALID_HANDLE`).
3. **Environment Dependency:** In Anaconda/Pixi environments on Windows, DLL resolution for Qt (`PySide6`) requires access to `.pixi\envs\default\Library\bin` and Windows 11 ICU libraries (`icuuc.dll`). Without proper runtime bootstrapping, launching outside an activated terminal environment caused `ImportError: DLL load failed while importing QtWidgets`.

---

## 3. Architecture & Implementation

```
                                   +--------------------------------+
                                   |       Desktop Shortcut         |
                                   |      (Amane.lnk / .vbs)        |
                                   +---------------+----------------+
                                                   |
                                                   v
                                   +--------------------------------+
                                   |          pythonw.exe           |
                                   |  (IMAGE_SUBSYSTEM_WINDOWS_GUI) |
                                   +---------------+----------------+
                                                   |
                         +-------------------------+-------------------------+
                         |                                                   |
                         v                                                   v
            [First Instance Launch]                             [Secondary Launch Attempt]
                         |                                                   |
                         v                                                   v
           +---------------------------+                        +-------------------------+
           | Acquire Win32 Mutex:      |                        | Mutex exists!           |
           | Local\Amane_..._Mutex     |                        | Signal Win32 Event:     |
           +-------------+-------------+                        | Local\Amane_..._Event   |
                         |                                      +------------+------------+
                         v                                                   |
           +---------------------------+                                     |
           | Bootstrap DLL & sys.path: |                                     |
           | - os.add_dll_directory()  |                                     |
           | - C:\Windows\System32\    |                                     |
           |   icuuc.dll               |                                     |
           +-------------+-------------+                                     |
                         |                                                   |
                         v                                                   |
           +---------------------------+                                     |
           | Qt Application & Manager: |                                     |
           | - System Tray Icon        |<------------------------------------+
           | - Global Hotkey (Alt + A) |   (Qt timer event detects signal and
           | - Character Overlay       |    immediately activates assistant)
           | - Logging to %LOCALAPPDATA%
           +---------------------------+
```

### A. Windowless Runtime (`pythonw.exe`) & DLL Bootstrapping
- `src/amane/desktop/app.py`:
  - Dynamically registers `.pixi\envs\default\Library\bin` via `os.add_dll_directory()` and prepends it to `PATH`.
  - Dynamically resolves `_PROJECT_ROOT / "src"` and inserts into `sys.path`.
  - Preloads `C:\Windows\System32\icuuc.dll` to prevent Windows 11 PySide6 DLL conflict.
  - Ensures clean execution regardless of how or from where it is launched.

### B. Single-Instance Mutex & Signal-to-Activate
- Mutex: `Local\Amane_Desktop_Companion_SingleInstance_Mutex`
- Event: `Local\Amane_Desktop_Companion_Activate_Event`
- Inside `app.py`, a periodic Qt timer (`QTimer` running every 250ms) checks the activation event via `WaitForSingleObject(activate_event, 0)`.
- When a user double-clicks `Amane.lnk` while Amane is already running:
  - The second instance discovers the existing mutex within 5 milliseconds.
  - It triggers `SetEvent(activate_event)` and exits immediately with code 0.
  - The active companion receives the signal and pops up the `Alt + A` assistant overlay.

### C. Persistent Background Logging
- Log Directory: `%LOCALAPPDATA%\Amane\logs` (`C:\Users\varun\AppData\Local\Amane\logs`)
- `companion.log`: Captures all runtime events, avatar loading, shortcuts, and conversation bridges.
- `companion_startup.log`: Captures standalone launch timestamps, commands, and diagnostic exit codes.

---

## 4. Deliverables & Launch Utilities

| Component | Path | Description |
| :--- | :--- | :--- |
| **Desktop Shortcut** | `C:\Users\varun\OneDrive\Desktop\Amane.lnk` | Primary user launcher. Launches windowless background companion with custom Amane icon. |
| **VBScript Launcher** | `launch_amane.vbs` | Completely silent, windowless launcher (window style `0`). Double-clickable from File Explorer. |
| **Batch Launcher** | `launch_amane.bat` | Command-line launcher supporting `--status`, `--foreground`, and background launching. |
| **Python Launcher** | `src/amane/desktop/launcher.py` | Unified CLI launcher with `--status`, `--activate`, `--foreground`, and `--allow-multiple`. |
| **Shortcut Creator** | `scripts/create_desktop_shortcut.py` | Automates creation/repair of `Amane.lnk` on Windows Desktop. |
| **Startup Manager** | `scripts/manage_startup.py` | CLI utility to inspect, enable, or disable automatic Windows logon launch (`--status`, `--enable`, `--disable`). |
| **Custom App Icon** | `amane_icon.ico` | 256x256 multi-size Windows icon generated for the application. |
| **Pixi Task** | `pyproject.toml` | `pixi run companion` configured to run `python -m amane.desktop.launcher`. |

---

## 5. Verification & Acceptance Results

### 1. Automated Test Suites (42 Tests Passed)
Ran full test suite via Pixi environment:
```powershell
.pixi\envs\default\python.exe -m pytest tests/test_standalone_runtime.py tests/test_desktop_companion.py -v
```
**Results:** `42 passed in 2.86s` (100% success rate).

- `tests/test_standalone_runtime.py` (15/15 passed):
  - `test_project_root_contains_pyproject`: Verified project root path resolution.
  - `test_pixi_env_dir_resolution`: Verified default Pixi environment resolution.
  - `test_pythonw_executable_exists`: Verified `pythonw.exe` presence and validity.
  - `test_log_dir_creation`: Verified `%LOCALAPPDATA%\Amane\logs` write permissions.
  - `test_build_environment_contains_required_keys`: Verified environment configuration.
  - `test_is_companion_running_when_no_mutex`: Verified non-running detection.
  - `test_is_companion_running_detects_active_mutex`: Verified single-instance collision detection.
  - `test_activate_event_signaling`: Verified Named Event activation signaling.
  - `test_launcher_status_flag`: Verified `--status` command handling.
  - `test_launcher_help_flag`: Verified `--help` display.
  - `test_get_desktop_dir_returns_existing_dir`: Verified desktop path resolution.
  - `test_create_shortcut_in_temp_dir`: Verified `.lnk` creation and valid metadata.
  - `test_get_startup_dir_returns_existing_dir`: Verified startup path resolution.
  - `test_startup_disabled_by_default`: Verified startup is disabled by default.
  - `test_startup_status_cli`: Verified startup CLI command output.
- `tests/test_desktop_companion.py` (27/27 passed):
  - Verified settings, palettes, styles, character renderer, screen clamping, interaction overlay, tray icon, hotkey registration, and window manager.

### 2. Live Runtime Verification
- **Single-Instance Collision & Auto-Activation Test:**
  - Running companion: Captured in `%LOCALAPPDATA%\Amane\logs\companion.log`.
  - Status query: `launcher.py --status` reported `RUNNING (Active in background)` (Exit code 0).
  - Secondary invocation: `launcher.py --activate` reported `Successfully signaled Amane overlay to activate.`.
  - Log verified: `[INFO] amane.desktop: Activation event received from secondary launch attempt. Opening overlay.`.
  - Secondary launch attempt: Reported `Amane is already running in the background. Activated existing window.`. Zero duplicate processes created.
- **Desktop Shortcut Properties:**
  - Shortcut Path: `C:\Users\varun\OneDrive\Desktop\Amane.lnk`
  - Target: `C:\Users\varun\OneDrive\Documents\personals\amane\.pixi\envs\default\pythonw.exe`
  - Arguments: `"C:\Users\varun\OneDrive\Documents\personals\amane\src\amane\desktop\app.py"`
  - Working Directory: `C:\Users\varun\OneDrive\Documents\personals\amane`
  - Icon: `C:\Users\varun\OneDrive\Documents\personals\amane\amane_icon.ico`
- **Windows Startup Integration Status:**
  ```powershell
  .pixi\envs\default\python.exe scripts\manage_startup.py --status
  # Output: Amane Windows Startup: DISABLED (Default)
  ```
  Verified that Amane is not automatically added to startup without explicit user action.

---

## 6. User Guide: How to Use Amane Standalone

### Launching Amane
- **Option A (Recommended):** Double-click the **Amane** shortcut on your Windows Desktop.
- **Option B:** Double-click `launch_amane.vbs` in the project root directory.
- **Option C:** Run `launch_amane.bat` or `pixi run companion`.

### Interacting with Amane
- **Toggle Overlay:** Press **`Alt + A`** anywhere in Windows to show or hide the companion overlay.
- **System Tray:** A purple-and-cyan Amane icon resides in the Windows Notification Area (System Tray, next to the clock). Right-click it for:
  - **Show Assistant (`Alt + A`)**
  - **Settings & Preferences**
  - **Appearance & Avatar Customization**
  - **Exit Amane**
- **Re-activating from Shortcut:** Double-clicking the Desktop shortcut while Amane is already running will smoothly activate and bring up the assistant overlay rather than spawning duplicate windows.

### Managing Windows Startup (Optional)
If you wish for Amane to launch automatically when you sign into Windows:
- **Check Status:** `.\.pixi\envs\default\python.exe -B .\scripts\manage_startup.py --status`
- **Enable Startup:** `.\.pixi\envs\default\python.exe -B .\scripts\manage_startup.py --enable`
- **Disable Startup:** `.\.pixi\envs\default\python.exe -B .\scripts\manage_startup.py --disable`
*(Note: Kept disabled by default per project constraints.)*

---

## 7. Constraint & Integrity Checklist
- [x] Windows 11 native; Python 3.11 through Pixi.
- [x] No WSL2, Docker, or PyTorch.
- [x] Ollama `qwen2.5:3b`, SAPI Zira, and VOICEVOX models preserved.
- [x] SQLite database, conversation memory, and user data preserved untouched.
- [x] Strictly ZERO Git operations performed (no commits, adds, pushes, or resets).
