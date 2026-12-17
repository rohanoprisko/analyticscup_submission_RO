from kloppy import skillcorner
import pandas as pd
# import accessible_space
from unravel.soccer import PressingIntensity, KloppyPolarsDataset, SoccerGraphConverter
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
from unravel.utils import add_graph_id_column, GraphDataset
import torch
from torch_geometric.loader import DataLoader
from unravel.classifiers import PyGLightningCrystalGraphClassifier
import pytorch_lightning as pyl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

def find_attacking_third_press(game_id):
    base = ("https://raw.githubusercontent.com/SkillCorner/opendata/refs/heads/master/data/matches/"f"{game_id}/{game_id}")
    fp = base +'_dynamic_events.csv'
    df = pl.read_csv(fp)
    interest= df[[ 'frame_start','frame_end','frame_physical_start','time_start','time_end','minute_start','second_start', 'team_id',
    'team_shortname','pressing_chain','pressing_chain_length','pressing_chain_end_type_id','pressing_chain_end_type','pressing_chain_index',
    'index_in_pressing_chain', 'player_in_possession_name','player_in_possession_position', 'event_subtype_id',
    'event_subtype','third_start','pass_direction_received','player_id','player_name']]
    i2=interest.filter((pl.col('pressing_chain')==True)&(pl.col('event_subtype')=='pressing')&(pl.col('third_start')=='attacking_third'))
    i2=i2.with_columns(pl.col('pressing_chain_end_type_id').cast(str),pl.lit(1).alias('poi'))
    i3=i2.with_columns(pl.when(pl.col('pressing_chain_end_type_id').is_not_null()).then(pl.lit(1)).otherwise(pl.lit(0)).alias('win_fp'),pl.lit(game_id).alias('game_id'))
    i4 = i3.with_columns((pl.int_ranges("frame_start", pl.col("frame_end") + 1).alias("nums")))
    flat = i4 ["nums"].explode().to_list()
    exploded = i4.explode("nums")
    flat_oi= exploded[['win_fp','nums','poi','player_id','player_name']]
    flat= exploded[['nums']]
    flat= flat['nums'].to_list()
    return flat_oi,flat

def find_attacking_third_press_team_specific(game_id,team_id_oi):
    base = ("https://raw.githubusercontent.com/SkillCorner/opendata/refs/heads/master/data/matches/"f"{game_id}/{game_id}")
    fp = base +'_dynamic_events.csv'
    df = pl.read_csv(fp)
    interest= df[[ 'frame_start','frame_end','frame_physical_start','time_start','time_end','minute_start','second_start', 'team_id',
    'team_shortname','pressing_chain','pressing_chain_length','pressing_chain_end_type_id','pressing_chain_end_type','pressing_chain_index',
    'index_in_pressing_chain', 'player_in_possession_name','player_in_possession_position', 'event_subtype_id',
    'event_subtype','third_start','pass_direction_received']]
    i2=interest.filter((pl.col('pressing_chain')==True)&(pl.col('team_id')==team_id_oi)&(pl.col('event_subtype')=='pressing')&(pl.col('third_start')=='attacking_third'))
    i2=i2.with_columns(pl.col('pressing_chain_end_type_id').cast(str))
    i3=i2.with_columns(pl.when(pl.col('pressing_chain_end_type_id').is_not_null()).then(pl.lit(1)).otherwise(pl.lit(0)).alias('win_fp'))
    i4 = i3.with_columns((pl.int_ranges("frame_start", pl.col("frame_end") + 1).alias("nums")))
    flat = i4 ["nums"].explode().to_list()
    exploded = i4.explode("nums")
    flat_oi= exploded[['win_fp','nums']]
    flat= exploded[['nums']]
    flat= flat['nums'].to_list()
    return flat_oi,flat,i3