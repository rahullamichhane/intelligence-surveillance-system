"""
Headless mode support for server/container environments.
"""
import os

# Global headless mode flag
headless_mode = False

# Output directory for saving frames in headless mode
output_dir = None


def is_headless():
    """Check if running in headless mode"""
    return headless_mode


def get_output_dir():
    """Get output directory path"""
    return output_dir


def set_headless(enabled: bool, output_path: str = None):
    """Set headless mode"""
    global headless_mode, output_dir
    headless_mode = enabled
    if output_path:
        output_dir = output_path
        os.makedirs(output_dir, exist_ok=True)


def has_display():
    """Check if DISPLAY is available"""
    return bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))