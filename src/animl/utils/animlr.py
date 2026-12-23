"""
Utils for animl-r
"""

from animl import __version__


def get_version():
    """Returns the version of animl-py."""
    return __version__


def check_exiftool(exiftool_path=None):
    """Checks if exiftool is installed and accessible.

    Args:
        exiftool_path (str): the exiftool program to check, e.g. a bundled copy; if None, it is looked up on PATH

    Returns:
        the exiftool version, or False if it can't be run
    """
    import exiftool
    try:
        with exiftool.ExifToolHelper(executable=exiftool_path) as et:
            return et.version
    except Exception as e:
        print(f"Error checking exiftool: {e}")
        return False


def check_onnx_cuda():
    """Checks if ONNX Runtime can actually run on a CUDA GPU (see cuda_usable)."""
    from animl.utils.general import cuda_usable
    return cuda_usable()
