###This is a py based oentierely on work from Joris Bekkers (shoutouts!)
##It creates an animation graphic of pressure on the ball something this project wanted to find more easily
### packages
from kloppy import skillcorner
from databallpy import get_game_from_kloppy
from databallpy.visualize import plot_soccer_pitch, plot_tracking_data
from databallpy.features.pitch_control import get_pitch_control_single_frame
import pandas as pd
# import accessible_space
from unravel.soccer import PressingIntensity, KloppyPolarsDataset
import polars as pl
import matplotlib.pyplot as plt
from unravel.soccer.dataset.kloppy_polars import Constant
import  matplotlib.pyplot as plt
import numpy as np
from mplsoccer import VerticalPitch,Pitch
import seaborn as sns
from matplotlib.animation import FuncAnimation
from scipy.spatial import Delaunay
import imageio_ffmpeg
import matplotlib as mpl
from datetime import timedelta
def create_animation_graphic(save_path,start_min,start_sec,end_min,end_sec,def_period,game_oi):
    FILE_PATH = save_path
    coordinates = "secondspectrum"
    dataset = skillcorner.load_open_data(
    match_id=game_oi, include_empty_frames=False,coordinates=coordinates,only_alive=True)
    print(dataset.metadata.teams)
    dataset2 = KloppyPolarsDataset(kloppy_dataset=dataset, orient_ball_owning=False)
    dataset2.settings.home_team_id = str(dataset2.settings.home_team_id)
    dataset2.data = dataset2.data.with_columns(pl.col("ball_owning_team_id").cast(pl.Utf8))
    model = PressingIntensity(dataset=dataset2)
    d = dataset2.data
    model.fit(
        start_time=pl.duration(minutes=start_min, seconds=start_sec),
        end_time=pl.duration(minutes=end_min, seconds=end_sec),
        period_id=def_period,
        method="teams",
        ball_method="max",
        orient="pressing",
        speed_threshold=2.0,
    )
    pitch = VerticalPitch(
        pitch_type=coordinates,
        pitch_length=dataset2.settings.pitch_dimensions.pitch_length,
        pitch_width=dataset2.settings.pitch_dimensions.pitch_width,
        pitch_color="white",
        line_color="#343131",
    )
    HOME_COLOR, HOME_GK_COLOR = "red", "grey"
    AWAY_COLOR, AWAY_GK_COLOR = "black", "green"
    BALL_COLOR = "orange"


    def __plot_settings(ax, row_players, column_players, speed_threshold: float = None):
        for t in ax.texts:
            t.set_text(t.get_text() + " %")
        ax.figure.axes[-1].yaxis.label.set_size(10)

        ax.tick_params(
            axis="both",
            which="major",
            labelsize=10,
            labelbottom=False,
            bottom=False,
            top=False,
            labeltop=True,
        )

        ax.tick_params(length=0)
        ax.xaxis.set_label_position("top")

        row_colors = [
            (
                (
                    HOME_COLOR
                    if player.is_home and not player.is_gk
                    else (
                        HOME_GK_COLOR
                        if player.is_home
                        else AWAY_COLOR if not player.is_gk else AWAY_GK_COLOR
                    )
                )
                if player is not None
                else BALL_COLOR
            )
            for player in row_players
        ]
        column_colors = [
            (
                (
                    HOME_COLOR
                    if player.is_home and not player.is_gk
                    else (
                        HOME_GK_COLOR
                        if player.is_home
                        else AWAY_COLOR if not player.is_gk else AWAY_GK_COLOR
                    )
                )
                if player is not None
                else BALL_COLOR
            )
            for player in column_players
        ]

        [t.set_color(color) for t, color in zip(ax.xaxis.get_ticklabels(), column_colors)]
        [t.set_color(color) for t, color in zip(ax.yaxis.get_ticklabels(), row_colors)]

        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=45)

        fontsize = 15
        if model._method == "teams":
            ax.set_ylabel(row_players[0].team_name, fontsize=fontsize)
            ax.set_xlabel(column_players[0].team_name, fontsize=fontsize)
        else:
            ax.set_ylabel("", fontsize=fontsize)
            ax.set_xlabel("", fontsize=fontsize)

        for t in ax.texts:
            t.set_text(t.get_text())
        if speed_threshold is not None:
            ax.set_title(f"Active Pressing [v > {speed_threshold}m/s]", fontsize=14)


    def __plot_dots(frame_data, ax):
        import matplotlib.patheffects as path_effects

        # Because we use VerticalPitch we flip x and y

        for r in frame_data.iter_rows(named=True):
            v, vy, vx, y, x = r["v"], r["vx"], r["vy"], r["x"], r["y"]
            is_ball = True if r["team_id"] == "ball" else False

            if not is_ball:
                player = dataset2.get_player_by_id(player_id=r["id"])

                color = (
                    HOME_COLOR
                    if player.is_home and not player.is_gk
                    else (
                        HOME_GK_COLOR
                        if player.is_home
                        else AWAY_COLOR if not player.is_gk else AWAY_GK_COLOR
                    )
                )
                ax.scatter(x, y, color=color, s=150)

                if v > 1.0:
                    ax.annotate(
                        "",
                        xy=(x + vx, y + vy),
                        xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", color=color, lw=3),
                    )
                # # Text with white border
                text = ax.text(
                    x,
                    y,
                    player.number,
                    color=color,
                    fontsize=8,
                    ha="center",
                    va="center",
                    zorder=5,
                )
                text.set_path_effects(
                    [
                        path_effects.Stroke(
                            linewidth=2, foreground="white"
                        ),  # White border
                        path_effects.Normal(),  # Restore normal text appearance
                    ]
                )
            else:
                ax.scatter(x, y, color=BALL_COLOR, s=50, zorder=10)


    def __plot_matrix(
        matrix, row_players, column_players, ax, speed_threshold: float = None
    ):

        df = pd.DataFrame(
            data=matrix,
            index=[p.number if p is not None else "ball" for p in row_players],
            columns=[p.number if p is not None else "ball" for p in column_players],
        )
        sns.heatmap(
            df * 100,
            xticklabels=True,
            yticklabels=True,
            cmap="hot_r",
            ax=ax,
            vmin=0,
            vmax=100,
            annot=True,
            fmt=".0f",
            square=True,
            linewidths=0.5,
            cbar=False,
        )
        __plot_settings(ax, row_players, column_players, speed_threshold)
        return ax
    def plot_pressing_intensity(row, ax1, ax2):
        period_id = row["period_id"]
        frame_id = row["frame_id"]

        row_players = [dataset2.get_player_by_id(player_id) for player_id in row["rows"]]
        column_players = [
            dataset2.get_player_by_id(player_id) for player_id in row["columns"]
        ]

        frame_data = model.dataset.filter(
            (pl.col("frame_id") == frame_id) & (pl.col("period_id") == period_id)
        )
        __plot_dots(frame_data=frame_data, ax=ax1)
        __plot_matrix(
            matrix=np.array([x for x in row["probability_to_intercept"]]),
            row_players=row_players,
            column_players=column_players,
            speed_threshold=model._speed_threshold,
            ax=ax2,
        )
    # %pip install imageio-ffmpeg

    # import imageio_ffmpeg
    # import matplotlib as mpl
    mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

    pitch = VerticalPitch(
        pitch_type=coordinates,
        pitch_length=dataset2.settings.pitch_dimensions.pitch_length,
        pitch_width=dataset2.settings.pitch_dimensions.pitch_width,
        pitch_color="white",
        line_color="#343131",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 10), gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)


    def update(idx):
        ax1.clear()
        ax2.clear()

        pitch.draw(ax=ax1)
        row = model.output.to_pandas().iloc[idx]
        plot_pressing_intensity(row, ax1, ax2)


    ani = FuncAnimation(fig, update, frames=len(model.output), repeat=False)
    ani.save(
        FILE_PATH,
        fps=dataset.metadata.frame_rate,
        extra_args=[
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ],
    )
    plt.close(fig)