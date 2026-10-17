"""Amane (天音) - Windows-first, local-first personal AI assistant."""

import site
import sys

# Ensure active environment site-packages take precedence over user site-packages
if hasattr(site, "USER_SITE") and site.USER_SITE in sys.path:
    sys.path.remove(site.USER_SITE)
    sys.path.append(site.USER_SITE)

__version__ = "0.1.0"
