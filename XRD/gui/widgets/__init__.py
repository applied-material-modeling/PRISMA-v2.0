# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
XRD GUI Widgets
===============
Reusable widget components for the XRD Data Analyzer.

These widgets are extracted from data_analyzer.py for
modularity, testability, and reuse.
"""

from XRD.gui.widgets.analysis_tab import AnalysisTab, HeatmapTab, ScatterplotTab
from XRD.gui.widgets.dataset_browser import (
    BulkLoadProgressDialog,
    BulkLoadWorker,
    DatasetListWidget,
)
from XRD.gui.widgets.plot_canvas import PlotCanvas

__all__ = [
    "PlotCanvas",
    "BulkLoadWorker",
    "BulkLoadProgressDialog",
    "DatasetListWidget",
    "AnalysisTab",
    "HeatmapTab",
    "ScatterplotTab",
]
