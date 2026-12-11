# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Plot Canvas Widget
==================
Matplotlib canvas for displaying XRD heatmaps and plots.

Extracted from data_analyzer.py for modularity.
"""

# Lazy import for testing compatibility
try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
except ImportError:
    # Fallback for headless testing
    from matplotlib.figure import FigureCanvasBase as FigureCanvas
import contextlib

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from XRD.core.logging_config import get_logger

logger = get_logger(__name__)


class PlotCanvas(FigureCanvas):
    """Matplotlib canvas for displaying plots."""

    def __init__(self, parent=None, width=10, height=8, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        self.selection_box = None  # Store selection box rectangle

        # Set figure background to match dark theme initially
        # Set figure background to match dark theme initially
        self.fig.patch.set_facecolor("#2d2d2d")

    def set_theme(self, theme):
        """Update canvas background color based on theme."""
        if theme == "light":
            color = "white"
        else:
            color = "#2d2d2d"
        self.fig.patch.set_facecolor(color)
        if hasattr(self.fig.axes, "lines") or hasattr(self.fig.axes, "collections"):
            # If plot exists, we might want to redraw?
            # For now just set background. plot_heatmap will handle full redraw.
            pass
        self.draw()

    def clear_plot(self):
        """Clear the current plot."""
        self.fig.clear()
        self.selection_box = None
        self.draw()

    def plot_heatmap(
        self,
        data,
        xlabel="Azimuth",
        ylabel="Time/Depth",
        colormap="viridis",
        vmin=None,
        vmax=None,
        cbar_label="",
        measurement_type="",
        azimuth_range=(-110, 110),
        spacing=5,
        title="",
        is_time_based=True,
        show_frame_ticks=False,
        frame_numbers=None,
        theme="dark",
    ):
        """Plot a heatmap matching the old visualization implementation.

        Args:
            theme: 'dark' (default) or 'light' (white background for export)
            frame_numbers: Array of actual frame numbers for Y-axis when show_frame_ticks is True
        """
        self.fig.clear()
        self.selection_box = None

        # Set font size for this figure only (matching old visualization)
        original_fontsize = mpl.rcParams["font.size"]
        mpl.rcParams.update({"font.size": 12})

        ax = self.fig.add_subplot(111)

        # Colorbar settings - use fraction and aspect for proper height matching
        cbar_kwargs = {
            "fraction": 0.046,  # Width of colorbar relative to axes
            "pad": 0.04,  # Space between plot and colorbar
            "aspect": 20,  # Height ratio (lower = shorter, higher = taller to match axes)
            "label": cbar_label,
        }

        # Lazy import: seaborn pulls in scipy.stats (~0.45s) and is only needed when a
        # heatmap is actually drawn, so importing it here (not at module load) speeds
        # up application startup. render_thumbnail() imports it the same way.
        import seaborn as sns

        if vmin is not None and vmax is not None:
            im = sns.heatmap(data, cmap=colormap, vmin=vmin, vmax=vmax, ax=ax, cbar_kws=cbar_kwargs)
        else:
            im = sns.heatmap(data, cmap=colormap, ax=ax, cbar_kws=cbar_kwargs)

        # Add title to the plot
        if title:
            ax.set_title(title, y=1.05)

        # Configure colorbar appearance
        # Theme configuration
        if theme == "light":
            bg_color = "white"
            text_color = "black"
            edge_color = "black"  # Black border in light mode
        else:  # dark
            bg_color = "#2d2d2d"
            text_color = "#f0f0f0"
            edge_color = "#555555"

        # Configure colorbar appearance (Edges)
        if hasattr(im, "collections") and len(im.collections) > 0:
            cbar = im.collections[0].colorbar
            if cbar:
                cbar.outline.set_edgecolor(edge_color)
                cbar.outline.set_linewidth(1.0)
                # Set label and tick color
                cbar.set_label(cbar_label, color=text_color)
                cbar.ax.yaxis.set_tick_params(color=text_color, labelcolor=text_color)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        # Configure axis tick formatting
        self.configure_axis_formatting(
            ax, data, azimuth_range, is_time_based, show_frame_ticks, frame_numbers
        )

        # Configure aspect ratio - lock at 1:1
        if hasattr(data, "index") and len(data.index) > 0:
            ax.set_box_aspect(1)  # Lock 1:1 aspect ratio

        self.fig.tight_layout(pad=1.5)

        # Set colors based on theme
        self.fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

        # Update text colors
        ax.xaxis.label.set_color(text_color)
        ax.yaxis.label.set_color(text_color)
        ax.tick_params(axis="x", colors=text_color, labelsize=10)
        ax.tick_params(axis="y", colors=text_color, labelsize=10)
        ax.title.set_color(text_color)

        # Colorbar text styling
        if hasattr(im, "collections") and len(im.collections) > 0:
            cbar = im.collections[0].colorbar
            if cbar:
                cbar.ax.yaxis.set_tick_params(color=text_color, labelsize=10)
                plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=text_color)
                cbar.outline.set_edgecolor(edge_color)
                cbar.outline.set_linewidth(1.0)

        self.draw()

        # Restore original font size
        mpl.rcParams.update({"font.size": original_fontsize})

    def configure_axis_formatting(
        self,
        ax,
        data,
        azimuth_range=(-110, 110),
        is_time_based=True,
        show_frame_ticks=False,
        frame_numbers=None,
    ):
        """Configure axis tick formatting to match old visualization implementation.

        Args:
            frame_numbers: Actual frame numbers to display when show_frame_ticks is True
        """
        # X-axis formatting (azimuth angles)
        if hasattr(data, "columns"):
            try:
                azimuths = np.array([float(col) for col in data.columns])
                az_min, az_max = azimuth_range

                # Calculate appropriate tick spacing
                angle_range = az_max - az_min
                if angle_range > 270:
                    tick_spacing = 60
                elif angle_range > 180:
                    tick_spacing = 45
                else:
                    tick_spacing = 30

                # Build tick list
                start = ((az_min + tick_spacing - 1) // tick_spacing) * tick_spacing
                end = (az_max // tick_spacing) * tick_spacing
                x_ticks = list(np.arange(start, end + 1, tick_spacing))

                # Ensure 0 is included if in range
                if az_min <= 0 <= az_max and 0 not in x_ticks:
                    x_ticks.append(0)
                    x_ticks.sort()

                # Add boundary tick if needed
                if az_max not in x_ticks and abs(x_ticks[-1] - az_max) > tick_spacing / 2:
                    x_ticks.append(az_max)

                # Find closest data points to desired ticks
                x_tick_indices = []
                x_tick_labels = []
                for tick in x_ticks:
                    if tick >= azimuths.min() and tick <= azimuths.max():
                        idx = np.abs(azimuths - tick).argmin()
                        x_tick_indices.append(idx)
                        x_tick_labels.append(f"{int(tick)}")

                ax.set_xticks(x_tick_indices)
                # Rotate labels to prevent overlap
                ax.set_xticklabels(x_tick_labels, rotation=45, ha="right", fontsize=10)

                # Set x-axis limits with margin
                ax.set_xlim(-1.5, data.shape[1] + 1.5)

            except (ValueError, IndexError):
                pass

        # Y-axis formatting based on data type
        if hasattr(data, "index") and len(data.index) > 0:
            try:
                # Priority: Show Frame Ticks override > Time Based > Frame Based
                if show_frame_ticks:
                    # Show ACTUAL frame numbers on Y-axis
                    if frame_numbers is not None and len(frame_numbers) == len(data.index):
                        # Use actual frame numbers
                        y_ticks = np.linspace(
                            0, len(data.index) - 1, min(15, len(data.index)), dtype=int
                        )
                        ax.set_yticks(y_ticks)
                        ax.set_yticklabels([f"{int(frame_numbers[i])}" for i in y_ticks])
                    else:
                        # Fallback to index
                        y_ticks = np.linspace(
                            0, len(data.index) - 1, min(15, len(data.index)), dtype=int
                        )
                        ax.set_yticks(y_ticks)
                        ax.set_yticklabels([f"{int(i)}" for i in y_ticks])
                    ax.set_ylabel("Frame Number")

                elif is_time_based:
                    y_ticks = np.linspace(0, len(data.index) - 1, 15, dtype=int)
                    ax.set_yticks(y_ticks)
                    ax.set_yticklabels([f"{data.index[i]:.2f}" for i in y_ticks])

                else:
                    y_ticks = np.arange(0, len(data.index), 20)
                    if len(y_ticks) > 0:
                        offset = len(data.index) - y_ticks[-1]
                        ax.set_yticks(np.flip(y_ticks + offset))
                        ax.set_yticklabels([f"{i:.0f}" for i in y_ticks])
            except (ValueError, IndexError):
                pass

    def draw_selection_box(self, frame_start, frame_end, azimuth_start, azimuth_end, data):
        """Draw a selection box overlay on the current plot."""
        if not self.fig.axes:
            return

        ax = self.fig.axes[0]

        # Clear existing selection box
        if self.selection_box:
            with contextlib.suppress(NotImplementedError):
                self.selection_box.remove()
            self.selection_box = None

        try:
            azimuths = np.array([float(col) for col in data.columns])

            # Find closest azimuth indices
            azimuth_start_idx = np.abs(azimuths - azimuth_start).argmin()
            azimuth_end_idx = np.abs(azimuths - azimuth_end).argmin()

            # Ensure correct order
            if azimuth_start_idx > azimuth_end_idx:
                azimuth_start_idx, azimuth_end_idx = azimuth_end_idx, azimuth_start_idx

            # Find frame indices
            frame_start_idx = None
            frame_end_idx = None

            for i, idx_value in enumerate(data.index):
                if frame_start_idx is None and idx_value >= frame_start:
                    frame_start_idx = i
                if idx_value <= frame_end:
                    frame_end_idx = i

            if frame_start_idx is None:
                frame_start_idx = 0
            if frame_end_idx is None:
                frame_end_idx = len(data.index) - 1

            # Ensure correct order
            if frame_start_idx > frame_end_idx:
                frame_start_idx, frame_end_idx = frame_end_idx, frame_start_idx

            # Create rectangle
            x = azimuth_start_idx - 0.5
            y = frame_start_idx - 0.5
            width = azimuth_end_idx - azimuth_start_idx + 1
            height = frame_end_idx - frame_start_idx + 1

            # Draw selection box
            self.selection_box = Rectangle(
                (x, y),
                width,
                height,
                linewidth=2,
                edgecolor="yellow",
                facecolor="yellow",
                alpha=0.3,
            )
            ax.add_patch(self.selection_box)
            self.draw()

        except Exception as e:
            logger.error("Error drawing selection box: %s", e)

    def clear_selection_box(self):
        """Clear the selection box if it exists."""
        if self.selection_box:
            with contextlib.suppress(NotImplementedError):
                self.selection_box.remove()
        self.selection_box = None
        self.draw()

    def get_last_clim(self):
        """Get the color limits (vmin, vmax) of the current heatmap."""
        if self.fig.axes and self.fig.axes[0].collections:
            return self.fig.axes[0].collections[0].get_clim()
        return None, None

    def render_thumbnail(self, data, params):
        """Generate a clean thumbnail image (no axes/text) of the plot."""
        import seaborn as sns
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from PySide6.QtGui import QImage, QPixmap

        # Create offline figure (small)
        thumb_fig = Figure(figsize=(2, 2), dpi=100)
        # Background color does not matter as we fill it, but safe match
        thumb_fig.patch.set_facecolor("#2d2d2d")

        ax = thumb_fig.add_subplot(111)
        ax.set_axis_off()  # No axes

        # Extract params
        vmin = params.get("vmin")
        vmax = params.get("vmax")
        if params.get("auto_scale"):
            vmin, vmax = None, None
        colormap = params.get("colormap", "viridis")

        # Plot just the heatmap
        # Note: cbar=False
        try:
            sns.heatmap(data, cmap=colormap, vmin=vmin, vmax=vmax, ax=ax, cbar=False)

            # Force square aspect ratio
            ax.set_box_aspect(1)

            # Remove margins completely
            thumb_fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

            # Render to buffer
            canvas = FigureCanvasAgg(thumb_fig)
            canvas.draw()

            buf = canvas.buffer_rgba()
            width, height = (
                int(thumb_fig.get_figwidth() * thumb_fig.get_dpi()),
                int(thumb_fig.get_figheight() * thumb_fig.get_dpi()),
            )
            img = QImage(buf, width, height, QImage.Format_RGBA8888)
            return QPixmap.fromImage(img)

        except Exception as e:
            logger.error("Error rendering thumbnail: %s", e)
            return None

    def plot_scatterplot(
        self,
        raw_x=None,
        raw_y=None,
        avg_x=None,
        avg_y=None,
        xlabel="X",
        ylabel="Y",
        title="",
        theme="dark",
        measurement_type="",
        secondary_x_data=None,
        secondary_x_label="",
        ymin=None,
        ymax=None,
        sliding_avg_x=None,
        sliding_avg_data=None,
        invert_x=False,
    ):
        """Plot a scatterplot with optional raw cloud, average line, and sliding average."""
        self.fig.clear()

        # Set font size
        original_fontsize = mpl.rcParams["font.size"]
        mpl.rcParams.update({"font.size": 12})

        ax = self.fig.add_subplot(111)

        # Theme colors
        if theme == "light":
            bg_color = "white"
            text_color = "black"
            point_color = "black"
            avg_line_color = "#007acc"
            edge_color = "black"
        else:  # dark
            bg_color = "#2d2d2d"
            text_color = "#f0f0f0"
            point_color = "#40a9ff"
            avg_line_color = "#4ecdc4"
            edge_color = "#555555"

        series_count = 0

        # Raw data cloud
        if raw_x is not None and raw_y is not None:
            ax.scatter(
                raw_x,
                raw_y,
                s=10,
                alpha=0.5 if avg_x is not None else 0.8,
                c=point_color,
                label="Raw Data",
                zorder=2,
            )
            series_count += 1

        # Average line
        if avg_x is not None and avg_y is not None:
            ax.plot(
                avg_x,
                avg_y,
                color=avg_line_color,
                linewidth=1.5,
                alpha=0.9,
                label="Average (Mean)",
                zorder=3,
            )
            series_count += 1

        # Sliding average overlay
        if sliding_avg_data is not None and sliding_avg_x is not None:
            smooth_color = "#ff6b6b" if theme == "dark" else "#cc0000"
            ax.plot(
                sliding_avg_x,
                sliding_avg_data,
                color=smooth_color,
                linewidth=2,
                alpha=0.9,
                label="Sliding Average",
                zorder=5,
            )
            series_count += 1

        if series_count >= 2:
            ax.legend(facecolor=bg_color, edgecolor=edge_color, labelcolor=text_color)

        # Apply Y-axis limits if specified
        if ymin is not None and ymax is not None:
            ax.set_ylim(ymin, ymax)

        # Set labels
        if title:
            # Increase padding to avoid overlap with ticks or frame
            ax.set_title(title, y=1.08, pad=15)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        # Styling
        self.fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

        # Explicitly allow auto aspect ratio to fill width
        ax.set_aspect("auto")

        ax.xaxis.label.set_color(text_color)
        ax.yaxis.label.set_color(text_color)
        ax.tick_params(axis="x", colors=text_color, labelsize=10)
        ax.tick_params(axis="y", colors=text_color, labelsize=10)
        ax.title.set_color(text_color)

        # Spines
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(edge_color)

        # Secondary Top Axis (If Passed)
        if secondary_x_data is not None and len(secondary_x_data) > 1:
            ax2 = ax.twiny()
            x_min, x_max = ax.get_xlim()
            s_min = secondary_x_data[0]
            s_max = secondary_x_data[-1]
            ax2.set_xlim(s_min, s_max)

            ax2.set_xlabel(secondary_x_label)
            ax2.xaxis.label.set_color(text_color)
            ax2.tick_params(axis="x", colors=text_color, labelsize=10)
            ax2.spines["top"].set_color(edge_color)
            ax2.spines["top"].set_visible(True)

        # Grid
        ax.grid(True, linestyle="--", alpha=0.3, color=edge_color)

        # Reverse x-axis tick labels (data stays in place, matches heatmap y-axis pattern)
        if invert_x:
            xlim = ax.get_xlim()
            ticks = ax.get_xticks()
            valid = [t for t in ticks if xlim[0] <= t <= xlim[1]]
            if valid:
                reversed_labels = [f"{v:.1f}" for v in reversed(valid)]
                ax.set_xticks(valid)
                ax.set_xticklabels(reversed_labels)

        # Use constrained_layout or tight_layout with padding
        self.fig.tight_layout(pad=2.0)
        self.draw()

        # Restore original font size
        mpl.rcParams.update({"font.size": original_fontsize})
