"""Process-local host ALSA routing for isolated Linux environments."""
import os
import sys
from pathlib import Path


def configure_host_audio():
    if sys.platform != 'linux':
        return
    config = Path('/usr/share/alsa/alsa.conf')
    plugins = Path('/usr/lib/alsa-lib')
    if config.is_file() and (plugins / 'libasound_module_pcm_pipewire.so').is_file():
        os.environ.setdefault('ALSA_CONFIG_PATH', str(config))
        os.environ.setdefault('ALSA_PLUGIN_DIR', str(plugins))
