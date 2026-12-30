# Optional KDE and Ollama integration

## Ollama user service

The optional user unit serves the existing `qwen2.5:3b` library at `127.0.0.1:11434`. It disables cloud features and pruning. Startup checks the installed Qwen tag before reporting readiness. systemd permits three starts within three minutes, waits five seconds before restart, and stops managed service processes after a ten-second shutdown budget. The unit allows one loaded model and one inference in progress, caps the server queue at two, and uses cgroup CPU and RAM limits. The model unloads after 90 seconds idle.

Confirm the intended endpoint and port owner before use. A temporary process already serving port 11434 must be stopped by its owner after active requests finish. From the Amane checkout, the guarded copy refuses to replace a previously installed unit.

```sh
mkdir -p ~/.config/systemd/user
if (umask 077; set -C; cat contrib/systemd/amane-ollama.service > ~/.config/systemd/user/amane-ollama.service); then
    systemctl --user daemon-reload
fi
```

After reviewing the installed unit, start it for the current session with `systemctl --user start amane-ollama.service`. Use `systemctl --user status amane-ollama.service` and Amane’s `/providers` command to check readiness. Fix the cause of a start-limit failure, then use `systemctl --user reset-failed amane-ollama.service` and start it again.

Enable startup at login only after explicit approval, using `systemctl --user enable --now amane-ollama.service`. To undo it, use `systemctl --user disable --now amane-ollama.service`. If uninstalling, remove only the unit you installed and run `systemctl --user daemon-reload`.

## KDE global shortcut

Follow [CachyOS setup](../docs/CACHYOS.md) to generate an activation entry for your checkout. In KDE System Settings → Keyboard → Shortcuts, choose **Amane Activate Overlay** and assign Alt+A after checking for conflicts. This entry starts a detached companion when needed and activates the existing instance otherwise. `kde/amane-activate.desktop` is an example. Use the generated entry for correct paths.
