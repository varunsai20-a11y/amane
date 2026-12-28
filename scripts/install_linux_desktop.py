"""Prepare or install create-only XDG desktop entries for this checkout."""
import argparse
import os
from pathlib import Path


def exec_argument(value):
    escaped = "".join("\\" + c if c in '\\"$`' else c for c in str(value))
    return '"' + escaped.replace("\\", "\\\\").replace("%", "%%") + '"'


def desktop_entry(root, *, activate=False):
    python = root / '.pixi/envs/default/bin/python'
    launcher = root / 'src/amane/desktop/launcher.py'
    command = f'{exec_argument(python)} {exec_argument(launcher)}'
    if activate:
        command += ' --activate'
    name = 'Amane Activate Overlay' if activate else 'Amane'
    return f'[Desktop Entry]\nType=Application\nName={name}\nExec={command}\nTerminal=false\nCategories=Utility;\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--autostart', action='store_true')
    parser.add_argument('--development', action='store_true', help='Use distinct development entry names')
    parser.add_argument('--preview', action='store_true', help='Print entries without installing')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    entries = {'amane.desktop': desktop_entry(root),
               'amane-activate.desktop': desktop_entry(root, activate=True)}
    if args.development:
        entries = {name.replace('amane', 'amane-linux-dev', 1): content.replace('Name=Amane', 'Name=Amane Linux Development')
                   for name, content in entries.items()}
    if args.preview:
        for name, content in entries.items():
            print(f'# {name}\n{content}')
        return
    if not (root / '.pixi/envs/default/bin/python').is_file():
        parser.error('Independent runtime missing. Approve and complete locked Pixi installation first.')
    def xdg(name, fallback):
        candidate = Path(os.environ.get(name, ''))
        return candidate if candidate.is_absolute() else Path.home() / fallback
    applications = xdg('XDG_DATA_HOME', '.local/share') / 'applications'
    targets = [(applications / name, content) for name, content in entries.items()]
    if args.autostart:
        name = 'amane-linux-dev.desktop' if args.development else 'amane.desktop'
        targets.append((xdg('XDG_CONFIG_HOME', '.config') / 'autostart' / name, entries[name]))
    if any(path.exists() or path.is_symlink() for path, _ in targets):
        parser.error('An entry already exists; review it separately. Nothing overwritten.')
    for path, content in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(content)
        print(path)


if __name__ == '__main__':
    main()
