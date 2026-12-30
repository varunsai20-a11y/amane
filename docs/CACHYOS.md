# CachyOS and KDE Plasma Wayland

Amane supports Linux x86-64 with glibc 2.39 or newer. Its locked Pixi environment runs independently of an IDE. The desktop uses PySide6 6.10.1 on Linux. A fresh profile starts in 2D. A character selected with **Set as Startup Default** is restored when Amane starts. Imported 3D characters use a separate renderer process and failed startup falls back to 2D. Set `AMANE_VRM_FPS_LIMIT=30` for a launch to reduce animation draws. Reduced motion remains available in companion settings.

## Start with an existing runtime

From the root of the checkout, run the launcher directly:

```sh
.pixi/envs/default/bin/python src/amane/desktop/launcher.py
.pixi/envs/default/bin/python src/amane/desktop/launcher.py --status
.pixi/envs/default/bin/python src/amane/desktop/launcher.py --activate
```

To start the terminal assistant with the installed local runtime:

```sh
PYTHONPATH=src .pixi/envs/default/bin/python -m amane
```

Extract the source bundle to a directory you own and run the commands from the extracted `amane` directory. For a newly provisioned checkout, use `pixi install --locked` once its dependency downloads are approved. If all locked packages are already cached, `pixi install --locked --offline` uses the local cache. Use an existing local Ollama service with the configured `qwen2.5:3b` model. If Ollama is not already responding, run `ollama serve` separately with the existing model store. See the [Ollama user-service guide](../contrib/README.md) for a model readiness check, bounded process restart, optional login startup and rollback. Check the active model and search-provider status with `/providers`. The launcher does not start Ollama automatically or provision models. Browser and voice assets have their own inventories and approval steps. [Pixi install reference](https://pixi.prefix.dev/latest/reference/cli/pixi/install/)

## Application entries and shortcut

Preview the normal and activation entries, then run the installer when ready to create the entries in the current user's XDG applications directory.

```sh
.pixi/envs/default/bin/python scripts/install_linux_desktop.py --preview
.pixi/envs/default/bin/python scripts/install_linux_desktop.py
```

Existing entries cause the installer to stop before replacement. Add `--development` for a parallel development installation. Login startup is optional through `--autostart`. KDE System Settings → Keyboard → Shortcuts can assign Alt+A to the installed Amane activation entry after checking for a conflict. Ctrl+A remains the application's standard Select All shortcut.

## Data and optional components

| Content | Default location or control |
|---|---|
| Database, managed characters and voice models | `~/.local/share/amane/` |
| Companion preferences | `~/.config/amane/` |
| Logs and process state | `~/.local/state/amane/` |
| Activation socket | `$XDG_RUNTIME_DIR/amane-companion` |
| Source and locked dependencies | The development checkout and its local Pixi prefix |
| Voice and character asset acquisition | [Asset setup](ASSETS.md) |
| Browser runtime | Install the Chromium build matching the locked Playwright version if you use supervised forms. |
| Managed HRNet and Vivi assets | Restore previously verified local copies using the existing managed asset workflow. [HRNet provenance](ASSETS.md) |

Honor absolute XDG overrides for each location. Back up a live SQLite database with SQLite's backup mechanism so committed WAL records are included. Keep databases, ongoing WAL and SHM, preferences and model staging outside the source bundle. Use disposable XDG locations for acceptance testing.

## Use the desktop assistant

| Feature | Where to find it |
|---|---|
| Chat and voice | Select **Open Assistant** in the tray. Use the microphone button for push-to-talk, and the overlay language button to switch response language. Both speech modes use playback-timed English subtitles. Japanese speech uses English input if preferred. |
| Voice preferences | **Voice & Subtitle Settings** in the tray configures speed, volume, voices, subtitle style and timing, microphone, output device, lip-sync intensity and translation fallback. |
| Character creation | **Appearance Settings → Character Library** in the tray. Choose the verified Vivi base when installed. Select a managed VRM and choose **Set as Startup Default**. 2D is the fallback. |
| Public job discovery | In chat, ask for current roles by title, location and experience. With configured search, Amane checks live Greenhouse, Lever and Ashby boards and labels cached records separately. Use `/jobs verify` to check a saved posting. Submission requires separate approval. |
| Research | Enter `/research <question>` with a configured search provider. Use `/read-public <HTTPS URL>` for an explicitly allowlisted site. |
| Laptop diagnostics and code | Use the overlay **Tools** menu for laptop diagnostics or choose a Python file. The file chooser authorizes just that selection. |
| Parallel public reading | Use `/run-public <HTTPS URL>` for an allowlisted page. Use `/tasks` to list active reads and `/tasks cancel <id>` to cancel one. |
| Optional providers | `/providers` shows configuration and experimental-mode status. |
| Local documents and history | **Tools → Read a local document** processes selected supported files locally. The terminal assistant offers `/find-history <text>` for recent messages in the active conversation. |
| MCP | Configure a trusted server only if needed. [Setup and permissions](L5_1_MCP.md) |

On KDE Wayland a session-only compositor script positions Amane’s avatar and chat together. It uses the available workspace around panels, updates placement after moves and size changes, and unloads when Amane exits. Closing chat leaves the avatar visible. Use the tray to open the assistant if the KDE shortcut is unavailable. Assign the shortcut to the **Amane activation** entry, rather than the foreground launcher. If an older entry already owns Alt+A, inspect its target in KDE System Settings before changing it.

## Release boundaries

Push-to-talk is the supported voice mode. Hands-free wake-word detection and continuous desktop listening are disabled by default and have no live KDE acceptance.

Screen OCR is disabled by default. The KDE ScreenCast portal granted the selected source, but its restricted PipeWire stream delivered no frame. Use **Read a local document** for English OCR of an image you already have. Developer opt-in to `AMANE_EXPERIMENTAL_SCREEN_OCR=1` exposes the experimental one-frame portal command. It requires consent and never writes a screenshot.

## Browser and search settings

Open **Tools → Browser and Search Settings** to configure absolute Obscura and Chromium executable paths and the semicolon-separated list of allowed public hosts. Direct HTTP remains available for those hosts. Use `/read-public --javascript <URL>` for Obscura-first retrieval or `/read-public --chromium <URL>` for offline rendering of a validated public response. The explicit Chromium route has page scripts and network requests disabled.

Enter a Tavily or Endless API key directly in its masked field. Keys are saved in the unlocked KDE wallet through Secret Service. Blank fields leave existing keys alone. Use `/providers` to check selection and connectivity after a live query. [Accepted release scope](RELEASE_2_0.md)

## PDF typography

On CachyOS the PDF exporter discovers installed DejaVu Sans for English text and currency such as ₹12,34,567. An installed compatible Japanese TrueType face can supply supported kana and kanji. The tested fallback is WenQuanYi Zen Hei with shared Han glyph forms. Text stays selectable and unsupported glyphs are reported. Use DOCX for scripts requiring shaping that the PDF exporter cannot perform.


### Local career filters

Live early-career search has no default location, graduation year or minimum salary. To set private defaults, create `career.toml` in Amane’s configuration directory, normally `~/.config/amane/`. Omit any field you do not want to use.

```toml
locations = ["Example City"]
graduation_year = 2030
preferred_salary_lpa = 10
```

An explicitly recognized location or year in a request takes priority over the file. The salary field ranks disclosed Indian annual compensation in lakh rupees. Listings with unknown pay can still appear. Keep the file outside the checkout. Locations and years used for a live search are sent to the selected search provider as search terms.
