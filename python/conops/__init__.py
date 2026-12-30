from importlib.metadata import version

from .graph import Graph
from .network import Network

__version__ = version("conops")

__all__ = ["Graph", "Network"]
