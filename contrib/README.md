# Optional KDE and Ollama integration

## Ollama user service

The optional unit serves the existing qwen2.5:3b library on loopback port 11434. It disables cloud and pruning, and it releases idle models. Confirm that the intended local endpoint is configured and that no other service owns the port. From the Amane checkout, after approving the login service change, run:

```sh
mkdir -p ~/.config/systemd/user
if (set -C; cat contrib/systemd/amane-ollama.service > ~/.config/systemd/user/amane-ollama.service); then
    systemctl --user daemon-reload
    systemctl --user enable --now amane-ollama.service
    systemctl --user is-active amane-ollama.service
    ollama list
fi
```

The guarded copy refuses an existing unit. If the unit is already present, review it before enabling or replacing it. Expect `qwen2.5:3b` in the model list. To undo login activation, run `systemctl --user disable --now amane-ollama.service`. If uninstalling, remove only the unit you installed and run `systemctl --user daemon-reload`. The repository supplies the unit and setup instructions. It has not enabled the service for you.

## KDE global shortcut

Follow [CachyOS setup](../docs/CACHYOS.md) to generate an activation entry for your checkout. In KDE System Settings → Keyboard → Shortcuts, choose **Amane Activate Overlay** and assign Alt+A after checking for conflicts. This entry starts a detached companion when needed and activates the existing instance otherwise. `kde/amane-activate.desktop` is an example. Use the generated entry for correct paths.
