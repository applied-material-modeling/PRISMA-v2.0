# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Visualization module - Data visualization and plotting
======================================================

Author(s): William Gonzalez, Adrian Guzman, Luke Davenport, Cinta Lorenzo-Martin
"""

from XRD.visualization.data_visualization import (
    GraphParams,
    GraphSetting,
    create_visualization,
    create_visualizations_from_datasets,
)
from XRD.visualization.plotting import (
    configure_plot_appearance,
    create_heatmap_plot,
    draw_heatmap,
    load_cof_data,
    prepare_heatmap_data,
    save_figure,
)

__all__ = [
    # Main visualization
    "create_visualization",
    "create_visualizations_from_datasets",
    "GraphParams",
    "GraphSetting",
    # Plotting functions
    "prepare_heatmap_data",
    "draw_heatmap",
    "create_heatmap_plot",
    "configure_plot_appearance",
    "load_cof_data",
    "save_figure",
]
